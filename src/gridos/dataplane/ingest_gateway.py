"""Ingest gateway for a centralised, zero-field-install deployment (design note: "pull the existing wireless streams through virtual API endpoints").

What arrives from pre-installed infrastructure is messy: different units, duplicate and out-of-order packets, device clocks that drift, readings that stop. The gateway
normalises units, rejects non-finite / impossible / future-dated values, drops duplicates, restores event-time order inside a reorder window, tracks per-source clock skew
and delivery latency (p50/p99), and flags points that went stale. It is the honest front door of the central core: every reading carries a quality flag
("good", "estimated", "stale", "suspect") and downstream analytics decide what to use. It does NOT make slow links fast: a cellular meter that reports every 15 minutes is
15 minutes old when it arrives (``control_envelope`` says what that allows).
"""
from __future__ import annotations

import math
import bisect
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from gridos.native import extension as _native

UNIT_TO_BASE = {"W": 1e-3, "kW": 1.0, "MW": 1e3, "Wh": 1e-3, "kWh": 1.0, "MWh": 1e3, "V": 1.0, "kV": 1e3, "A": 1.0, "Hz": 1.0, "var": 1e-3, "kvar": 1.0, "Mvar": 1e3, "pu": 1.0}


@dataclass
class Reading:
    point: str
    ts: float                    # event time stamped by the device
    value: float
    unit: str = "kW"
    recv_ts: float | None = None  # arrival time at the gateway
    quality: str = "good"


class IngestGateway:
    def __init__(self, reorder_window_s: float = 30.0, max_future_s: float = 5.0, limits: dict | None = None, stale_s: float = 900.0,
                 max_buffer: int = 100_000):
        if reorder_window_s < 0 or max_future_s < 0 or stale_s <= 0 or max_buffer <= 0:
            raise ValueError("invalid ingest timing or buffer limit")
        self.reorder_window_s, self.max_future_s, self.stale_s = reorder_window_s, max_future_s, stale_s
        self.max_buffer = max_buffer
        self.limits = limits or {}                         # point -> (low, high) in base units
        self.seen: dict[str, set] = defaultdict(set)
        self.buf: list[Reading] = []
        self.last_ts: dict[str, float] = {}
        self.latency: dict[str, list] = defaultdict(list)
        self.rejects: dict[str, int] = defaultdict(int)
        self.out_of_order = self.accepted = 0
        self.backpressure_drops = self.backpressure_events = self.buffer_high_water = 0

    def push(self, r: Reading, now: float | None = None) -> bool:
        now = r.recv_ts if now is None else now
        base = UNIT_TO_BASE.get(r.unit)
        if base is None:
            self.rejects["unknown_unit"] += 1; return False
        if not isinstance(r.value, (int, float)) or not math.isfinite(r.value):
            self.rejects["non_finite"] += 1; return False
        if now is not None and r.ts > now + self.max_future_s:
            self.rejects["future_timestamp"] += 1; return False
        key = round(r.ts, 3)
        if key in self.seen[r.point]:
            self.rejects["duplicate"] += 1; return False
        if len(self.buf) >= self.max_buffer:
            self.rejects["backpressure"] += 1
            self.backpressure_drops += 1
            self.backpressure_events += 1
            return False
        v = r.value * base
        lim = self.limits.get(r.point)
        q = r.quality
        if lim and not (lim[0] <= v <= lim[1]):
            q = "suspect"; self.rejects["out_of_range_flagged"] += 1
        if r.point in self.last_ts and r.ts < self.last_ts[r.point]:
            self.out_of_order += 1
        self.last_ts[r.point] = max(self.last_ts.get(r.point, r.ts), r.ts)
        self.seen[r.point].add(key)
        if now is not None:
            self.latency[r.point].append(now - r.ts)
        self.buf.append(Reading(r.point, r.ts, v, "base", now, q)); self.accepted += 1
        self.buffer_high_water = max(self.buffer_high_water, len(self.buf))
        return True

    def release(self, now: float) -> list[Reading]:
        """Readings older than the reorder window, in event-time order (what the analytics may consume now)."""
        ready = sorted([r for r in self.buf if r.ts <= now - self.reorder_window_s], key=lambda r: (r.ts, r.point))
        self.buf = [r for r in self.buf if r.ts > now - self.reorder_window_s]
        return ready

    def backpressure_metrics(self) -> dict[str, int]:
        return {
            "queue_depth": len(self.buf),
            "queue_capacity": self.max_buffer,
            "queue_high_water": self.buffer_high_water,
            "backpressure_events": self.backpressure_events,
            "dropped_readings": self.backpressure_drops,
        }

    def stale_points(self, now: float) -> list[str]:
        return sorted(p for p, t in self.last_ts.items() if now - t > self.stale_s)

    def latency_stats(self, point: str | None = None) -> dict:
        xs = sorted(x for p, v in self.latency.items() if point in (None, p) for x in v)
        if not xs:
            return {}
        return {"p50_s": xs[len(xs) // 2], "p99_s": xs[min(int(len(xs) * 0.99), len(xs) - 1)], "n": len(xs)}

    def clock_skew(self, point: str) -> float:
        """Median of (arrival - event time): latency plus device clock offset; a persistent value near 0 or negative means a device clock ahead of the gateway."""
        xs = sorted(self.latency.get(point, []))
        return xs[len(xs) // 2] if xs else float("nan")


@dataclass(frozen=True)
class PMUFrame:
    source: str
    timestamp: float
    values: dict[str, float]


@dataclass(frozen=True)
class AlignedPMUFrame:
    timestamp: float
    values: dict[str, dict[str, float]]


class SynchrophasorTimeAligner:
    """Jitter-tolerant event-time aligner for C37.118 frame streams.

    ``reporting_rate_hz`` is the PMU reporting rate (not the 50/60 Hz system
    frequency). Frames are linearly interpolated only when bracketed by valid
    samples; outputs wait for the configured arrival-lateness allowance.
    """

    def __init__(self, reporting_rate_hz: float = 50.0, lateness_s: float = 0.04, max_gap_s: float | None = None,
                 max_frames_per_source: int = 256, expected_sources: tuple[str, ...] | None = None):
        if reporting_rate_hz <= 0 or lateness_s < 0 or max_frames_per_source < 2:
            raise ValueError("invalid PMU alignment settings")
        self.period_s = 1.0 / reporting_rate_hz
        self.lateness_s = lateness_s
        self.max_gap_s = max_gap_s if max_gap_s is not None else 2.5 * self.period_s
        if self.max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive")
        self.max_frames_per_source = max_frames_per_source
        self.expected_sources = tuple(expected_sources or ())
        self.frames: dict[str, list[PMUFrame]] = defaultdict(list)
        self.next_grid_ts: float | None = None
        self.metrics = {"accepted": 0, "duplicates": 0, "late": 0, "invalid": 0, "overflow": 0, "aligned": 0, "alignment_gaps": 0}
        self.buffer_high_water = 0

    def push(self, source: str, timestamp: float, values: dict[str, float]) -> bool:
        if self.expected_sources and source not in self.expected_sources:
            self.metrics["invalid"] += 1
            return False
        try:
            invalid = not source or not math.isfinite(timestamp) or not values or any(not math.isfinite(float(v)) for v in values.values())
        except (TypeError, ValueError, OverflowError):
            invalid = True
        if invalid:
            self.metrics["invalid"] += 1
            return False
        q = self.frames[source]
        stamps = [f.timestamp for f in q]
        idx = bisect.bisect_left(stamps, timestamp)
        if idx < len(q) and q[idx].timestamp == timestamp:
            self.metrics["duplicates"] += 1
            return False
        if self.next_grid_ts is not None and timestamp < self.next_grid_ts - self.period_s:
            self.metrics["late"] += 1
            return False
        q.insert(idx, PMUFrame(source, timestamp, {k: float(v) for k, v in values.items()}))
        if len(q) > self.max_frames_per_source:
            q.pop(0)
            self.metrics["overflow"] += 1
        self.metrics["accepted"] += 1
        self.buffer_high_water = max(self.buffer_high_water, sum(len(v) for v in self.frames.values()))
        return True

    def release(self, now: float) -> list[AlignedPMUFrame]:
        """Release complete, interpolated frames whose jitter deadline has elapsed."""
        if not math.isfinite(now):
            raise ValueError("now must be finite")
        if not self.frames or (self.expected_sources and not set(self.expected_sources).issubset(self.frames)):
            return []
        if self.next_grid_ts is None:
            first_common = max(self.frames[s][0].timestamp for s in self.expected_sources) if self.expected_sources else min(q[0].timestamp for q in self.frames.values())
            self.next_grid_ts = math.ceil(first_common / self.period_s - 1e-12) * self.period_s
        latest_safe = min(q[-1].timestamp for q in self.frames.values() if q) - self.lateness_s
        limit = min(latest_safe, now - self.lateness_s)
        result = []
        while self.next_grid_ts <= limit + 1e-12:
            t = self.next_grid_ts
            values = {}
            for source, q in self.frames.items():
                stamps = [f.timestamp for f in q]
                right = bisect.bisect_left(stamps, t)
                if right < len(q) and abs(q[right].timestamp - t) <= 1e-12:
                    values[source] = dict(q[right].values)
                elif right > 0 and right < len(q):
                    left_frame, right_frame = q[right - 1], q[right]
                    gap = right_frame.timestamp - left_frame.timestamp
                    if gap > self.max_gap_s or set(left_frame.values) != set(right_frame.values):
                        break
                    ratio = (t - left_frame.timestamp) / gap
                    keys = tuple(left_frame.values)
                    if _native is not None:
                        try:
                            interpolated = _native.interpolate_many(
                                np.fromiter((left_frame.values[k] for k in keys), dtype=np.float64),
                                np.fromiter((right_frame.values[k] for k in keys), dtype=np.float64),
                                ratio,
                            )
                            values[source] = dict(zip(keys, map(float, interpolated)))
                        except (RuntimeError, ValueError):
                            values[source] = {k: left_frame.values[k] + ratio * (right_frame.values[k] - left_frame.values[k]) for k in keys}
                    else:
                        values[source] = {k: left_frame.values[k] + ratio * (right_frame.values[k] - left_frame.values[k]) for k in keys}
                else:
                    break
            else:
                result.append(AlignedPMUFrame(t, values))
                self.metrics["aligned"] += 1
                self.next_grid_ts += self.period_s
                for q in self.frames.values():
                    while len(q) > 2 and q[1].timestamp < self.next_grid_ts:
                        q.pop(0)
                continue
            self.metrics["alignment_gaps"] += 1
            self.next_grid_ts += self.period_s
        return result

    def backpressure_metrics(self) -> dict[str, int]:
        depth = sum(len(q) for q in self.frames.values())
        return {
            "queue_depth": depth,
            "queue_capacity": self.max_frames_per_source * max(len(self.frames), 1),
            "queue_high_water": self.buffer_high_water,
            "queue_overflow": self.metrics["overflow"],
            "late_frames": self.metrics["late"],
        }
