"""Tiered time-series store: hot (SQLite, raw), warm (1-minute rollups), cold (gzip files per day, Parquet when pyarrow is present).

This is the architecture of the design note's Hot/Warm/Cold layers with stand-in engines: SQLite instead of InfluxDB/TimescaleDB
(``to_influx_lines`` / ``timescale_ddl`` emit what those engines ingest) and gzip/Parquet files instead of an object store (the same
files can be put on S3/MinIO). Compaction is crash-safe per day (rows are deleted from hot only after the cold file is closed and re-read).
"""
from __future__ import annotations

import csv
import gzip
import math
import os
import sqlite3
import time
from pathlib import Path

import numpy as np

from gridos.native import extension as _native


def swing_door_trend(rows, max_error: float = 0.0) -> list[tuple[float, float]]:
    """Compress ordered (timestamp, value) points with a bounded-error SDT.

    ``max_error=0`` preserves every raw point exactly (lossless). Positive
    tolerance retains turning points while bounding deviation from the line
    between retained samples.
    """
    if not math.isfinite(max_error) or max_error < 0:
        raise ValueError("max_error must be non-negative")
    points = [(float(ts), float(value)) for ts, value in rows]
    if any(not math.isfinite(ts) or not math.isfinite(value) for ts, value in points):
        raise ValueError("timestamps and values must be finite")
    if any(points[i][0] >= points[i + 1][0] for i in range(len(points) - 1)):
        raise ValueError("timestamps must be strictly increasing")
    if _native is not None:
        try:
            timestamps, values = _native.swinging_door_trend(
                np.fromiter((point[0] for point in points), dtype=np.float64),
                np.fromiter((point[1] for point in points), dtype=np.float64),
                max_error,
            )
            return list(zip(map(float, timestamps), map(float, values)))
        except (RuntimeError, ValueError):
            pass
    if len(points) < 3 or max_error == 0:
        return points

    output = [points[0]]
    anchor = 0
    lower, upper = float("-inf"), float("inf")
    idx = 1
    while idx < len(points) - 1:
        dt = points[idx][0] - points[anchor][0]
        low = (points[idx][1] - max_error - points[anchor][1]) / dt
        high = (points[idx][1] + max_error - points[anchor][1]) / dt
        if low > upper or high < lower:
            retained = points[idx - 1]
            output.append(retained)
            anchor = idx - 1
            lower, upper = float("-inf"), float("inf")
            continue
        lower, upper = max(lower, low), min(upper, high)
        idx += 1
    if output[-1] != points[-1]:
        output.append(points[-1])
    return output


class TieredStore:
    def __init__(self, root: str | os.PathLike, hot_s: float = 7 * 86400, warm_s: float = 30 * 86400):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "cold").mkdir(exist_ok=True)
        self.hot_s, self.warm_s = hot_s, warm_s
        self.db = sqlite3.connect(str(self.root / "hot.sqlite"))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS points(series TEXT NOT NULL, ts REAL NOT NULL, value REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS ix_points ON points(series, ts);
        CREATE TABLE IF NOT EXISTS rollup1m(series TEXT NOT NULL, minute INTEGER NOT NULL, n INTEGER, mean REAL, vmin REAL, vmax REAL,
                                            PRIMARY KEY(series, minute));
        """)

    # ----------------------------------------------------------------- write
    def write(self, series: str, ts: float, value: float) -> None:
        self.db.execute("INSERT INTO points VALUES (?,?,?)", (series, ts, value))

    def write_many(self, rows) -> None:
        self.db.executemany("INSERT INTO points VALUES (?,?,?)", rows)
        self.db.commit()

    def write_trended(self, series: str, rows, max_error: float = 0.0) -> dict:
        """Compress one ordered batch then persist retained raw points."""
        source = list(rows)
        compressed = swing_door_trend(source, max_error)
        self.write_many((series, ts, value) for ts, value in compressed)
        return {"input_points": len(source), "stored_points": len(compressed), "max_error": max_error,
                "lossless": max_error == 0.0}

    def write_summary(self, series: str, t0: float, t1: float, n: int, mean: float, vmin: float, vmax: float) -> None:
        """Store an edge summary directly as a rollup row (it never existed as raw points)."""
        m = int(t0 // 60)
        self.db.execute("""INSERT INTO rollup1m VALUES (?,?,?,?,?,?) ON CONFLICT(series, minute) DO UPDATE SET
            mean=(mean*n + excluded.mean*excluded.n)/(n+excluded.n), vmin=min(vmin, excluded.vmin), vmax=max(vmax, excluded.vmax), n=n+excluded.n""",
                        (series, m, n, mean, vmin, vmax))
        self.db.commit()

    # ----------------------------------------------------------------- compaction
    def _cold_path(self, day: int) -> Path:
        ext = ".parquet" if _pyarrow() else ".csv.gz"
        return self.root / "cold" / f"day_{day}{ext}"

    def compact(self, now: float) -> dict:
        """hot -> warm rollups (everything older than hot_s) and warm -> cold (rollups older than warm_s)."""
        cut = now - self.hot_s
        cur = self.db.execute("""SELECT series, CAST(ts/60 AS INTEGER) AS m, COUNT(*), AVG(value), MIN(value), MAX(value)
                                 FROM points WHERE ts < ? GROUP BY series, m""", (cut,))
        rows = cur.fetchall()
        for s, m, n, mean, vmin, vmax in rows:
            self.db.execute("""INSERT INTO rollup1m VALUES (?,?,?,?,?,?) ON CONFLICT(series, minute) DO UPDATE SET
                mean=(mean*n + excluded.mean*excluded.n)/(n+excluded.n), vmin=min(vmin, excluded.vmin), vmax=max(vmax, excluded.vmax), n=n+excluded.n""",
                            (s, m, n, mean, vmin, vmax))
        raw_rows = self.db.execute("SELECT series, ts, value FROM points WHERE ts < ? ORDER BY ts", (cut,)).fetchall()
        # the raw points also go to cold storage (by day) before they leave hot: the "data lake" keeps full resolution for AI training
        by_day: dict[int, list] = {}
        for s, ts, v in raw_rows:
            by_day.setdefault(int(ts // 86400), []).append((s, ts, v))
        written = 0
        for day, rs in by_day.items():
            written += self._append_cold(day, rs)
        self.db.execute("DELETE FROM points WHERE ts < ?", (cut,))
        self.db.commit()
        # warm retention: drop rollups older than warm_s (their raw is in cold)
        wcut = int((now - self.warm_s) // 60)
        self.db.execute("DELETE FROM rollup1m WHERE minute < ?", (wcut,))
        self.db.commit()
        return {"rollup_rows": len(rows), "raw_moved_to_cold": written, "days": sorted(by_day)}

    def _append_cold(self, day: int, rows: list) -> int:
        p = self._cold_path(day)
        old = list(self._read_cold_file(p)) if p.exists() else []
        allrows = old + rows
        if _pyarrow():
            import pyarrow as pa, pyarrow.parquet as pq
            tbl = pa.table({"series": [r[0] for r in allrows], "ts": [r[1] for r in allrows], "value": [r[2] for r in allrows]})
            tmp = p.with_suffix(".tmp"); pq.write_table(tbl, str(tmp), compression="zstd"); os.replace(tmp, p)
        else:
            tmp = p.with_name(p.name + ".tmp")
            with gzip.open(tmp, "wt", newline="") as f:
                w = csv.writer(f); w.writerows(allrows)
            os.replace(tmp, p)
        if len(list(self._read_cold_file(p))) != len(allrows):
            raise IOError("cold file verification failed")
        return len(rows)

    def _read_cold_file(self, p: Path):
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq
            t = pq.read_table(str(p)).to_pydict()
            yield from zip(t["series"], t["ts"], t["value"])
        else:
            with gzip.open(p, "rt", newline="") as f:
                for r in csv.reader(f):
                    yield r[0], float(r[1]), float(r[2])

    # ----------------------------------------------------------------- query
    def query(self, series: str, t0: float, t1: float, resolution: str = "auto") -> list[tuple]:
        """(ts, value) from raw points (hot, then cold) or (minute_start_ts, mean) from rollups when resolution is 'minute' or the range is
        wider than the hot tier; ``resolution='raw'`` forces raw."""
        out = []
        if resolution in ("auto", "raw"):
            out = list(self.db.execute("SELECT ts, value FROM points WHERE series=? AND ts>=? AND ts<? ORDER BY ts", (series, t0, t1)))
            for day in range(int(t0 // 86400), int(t1 // 86400) + 1):
                p = self._cold_path(day)
                if p.exists():
                    out += [(ts, v) for s, ts, v in self._read_cold_file(p) if s == series and t0 <= ts < t1]
            out.sort()
            if out or resolution == "raw":
                return out
        rows = self.db.execute("SELECT minute*60, mean FROM rollup1m WHERE series=? AND minute>=? AND minute<? ORDER BY minute", (series, int(t0 // 60), int(t1 // 60) + 1)).fetchall()
        return rows

    def rollups(self, series: str, t0: float, t1: float) -> list[tuple]:
        return self.db.execute("SELECT minute*60, n, mean, vmin, vmax FROM rollup1m WHERE series=? AND minute>=? AND minute<? ORDER BY minute",
                               (series, int(t0 // 60), int(t1 // 60) + 1)).fetchall()

    def sizes(self) -> dict:
        hot = self.db.execute("SELECT COUNT(*) FROM points").fetchone()[0]
        warm = self.db.execute("SELECT COUNT(*) FROM rollup1m").fetchone()[0]
        cold_bytes = sum(f.stat().st_size for f in (self.root / "cold").glob("day_*"))
        return {"hot_points": hot, "warm_rows": warm, "cold_bytes": cold_bytes, "hot_sqlite_bytes": (self.root / "hot.sqlite").stat().st_size}

    def close(self) -> None:
        self.db.commit(); self.db.close()


def _pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


def to_influx_lines(series: str, rows, measurement: str = "gridos", tag: str = "point") -> str:
    """InfluxDB line protocol (timestamps in ns) for a list of (ts_seconds, value)."""
    esc = series.replace(",", r"\,").replace(" ", r"\ ").replace("=", r"\=")
    return "\n".join(f"{measurement},{tag}={esc} value={v!r} {int(ts * 1e9)}" for ts, v in rows)


def timescale_ddl() -> str:
    return ("CREATE TABLE IF NOT EXISTS points (series TEXT NOT NULL, ts TIMESTAMPTZ NOT NULL, value DOUBLE PRECISION NOT NULL);\n"
            "SELECT create_hypertable('points', 'ts', if_not_exists => TRUE);\n"
            "CREATE INDEX IF NOT EXISTS ix_points ON points (series, ts DESC);\n"
            "ALTER TABLE points SET (timescaledb.compress, timescaledb.compress_segmentby = 'series');\n"
            "SELECT add_compression_policy('points', INTERVAL '7 days', if_not_exists => TRUE);")
