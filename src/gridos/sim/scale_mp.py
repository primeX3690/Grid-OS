"""10^6 meter agents across worker processes, with lossy and feeder-correlated communications.

Each worker process owns n/W meters as a vectorised struct-of-arrays agent population (MeterFleet; one 'agent' = one row — this is
not 10^6 Python objects) split into feeders, applies its own communications model every step (per-attempt loss + corruption with
retries, plus whole-feeder dark events), and sends the head-end only a handful of aggregates over a pipe. The head-end merges W
tuples and estimates the total (raw / baseline-filled). Randomness is seeded by (seed, worker, step), so a run is reproducible and
`reference_step` (same sub-fleets in one process) must equal the multi-process result exactly.
Honest limits: processes on one machine, pipes instead of a network; the sandbox this was developed on has ONE core, so wall-clock
speed-up with W cannot be measured there — `worker_cpu_ms` per process is reported so the scaling can be read off on a real multi-core.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass

import numpy as np

from .scale import MeterFleet


@dataclass(frozen=True)
class CommsModel:
    p_loss: float = 0.10            # per attempt, frame lost
    p_corrupt: float = 0.05         # per attempt, frame corrupted (CRC rejects it, so it is a loss)
    retries: int = 2                # extra attempts
    p_feeder_dark: float = 0.02     # probability that a whole feeder is dark for this step (data concentrator / backhaul down)

    @property
    def p_fail_attempt(self) -> float:
        return 1 - (1 - self.p_loss) * (1 - self.p_corrupt)

    @property
    def p_read_fail(self) -> float:
        return self.p_fail_attempt ** (self.retries + 1)


def _local_step(fleet: MeterFleet, seed: int, wid: int, step: int, hour: float, f: float, sun: float, comms: CommsModel) -> tuple:
    rng = np.random.default_rng([seed, wid, step])
    truth = fleet.meter_kw(hour, f, sun).astype(np.float64)
    base = (fleet._expected(hour, f) * fleet.model_err - fleet.solar * sun).astype(np.float64)
    dark_f = rng.random(fleet.shards) < comms.p_feeder_dark
    ok_read = rng.random(fleet.n) >= comms.p_read_fail
    got = ok_read & ~dark_f[fleet.shard]
    attempts = np.minimum(rng.geometric(1 - comms.p_fail_attempt, fleet.n), comms.retries + 1)
    attempts = np.where(dark_f[fleet.shard], comms.retries + 1, attempts)
    return (float(truth.sum()), float(truth[got].sum()), float(base[~got].sum()), int(got.sum()), int(attempts.sum()), int(dark_f.sum()), int(fleet.n))


def _worker(conn, wid: int, n_local: int, feeders_local: int, seed: int) -> None:
    fleet = MeterFleet(n_local, feeders_local, seed + 1000 * wid)
    conn.send(("ready", fleet.memory_mb))
    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            break
        _, step, hour, f, sun, comms = msg
        c0 = time.process_time()
        res = _local_step(fleet, seed, wid, step, hour, f, sun, comms)
        conn.send(("done", res, (time.process_time() - c0) * 1e3))
    conn.close()


def _split(n: int, feeders: int, workers: int) -> list[tuple[int, int]]:
    ns = [n // workers + (1 if i < n % workers else 0) for i in range(workers)]
    fs = [feeders // workers + (1 if i < feeders % workers else 0) for i in range(workers)]
    return list(zip(ns, fs))


def _merge(parts: list) -> dict:
    truth, recv, base_missing, n_recv, attempts, dark, n = (sum(p[i] for p in parts) for i in range(7))
    est = recv + base_missing
    return {"meters": n, "truth_kw": truth, "received_kw": recv, "estimate_kw": est, "reads_ok": n_recv, "read_success": n_recv / n,
            "attempts_per_meter": attempts / n, "dark_feeders": dark,
            "raw_error_pct": (recv - truth) / truth * 100, "estimate_error_pct": (est - truth) / truth * 100}


class FleetMP:
    def __init__(self, n: int = 1_000_000, feeders: int = 1000, workers: int = 4, seed: int = 0):
        self.n, self.feeders, self.workers, self.seed = n, feeders, workers, seed
        ctx = mp.get_context()
        self.pipes, self.procs, self.mem = [], [], []
        for wid, (nl, fl) in enumerate(_split(n, feeders, workers)):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, wid, nl, fl, seed), daemon=True)
            p.start(); b.close()
            self.pipes.append(a); self.procs.append(p)
        for a in self.pipes:
            self.mem.append(a.recv()[1])
        self.step_i = 0

    def step(self, hour: float = 19.0, f: float = 50.0, sun: float = 0.0, comms: CommsModel = CommsModel()) -> dict:
        t0 = time.perf_counter()
        for a in self.pipes:
            a.send(("step", self.step_i, hour, f, sun, comms))
        replies = [a.recv() for a in self.pipes]
        wall = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        out = _merge([r[1] for r in replies])
        out.update({"step": self.step_i, "wall_ms": wall, "worker_cpu_ms": [round(r[2], 1) for r in replies], "merge_ms": (time.perf_counter() - t1) * 1e3,
                    "worker_mem_mb": [round(m, 1) for m in self.mem]})
        self.step_i += 1
        return out

    def close(self) -> None:
        for a in self.pipes:
            try:
                a.send(("stop",))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def reference_step(n: int, feeders: int, workers: int, seed: int, step: int, hour: float = 19.0, f: float = 50.0, sun: float = 0.0,
                   comms: CommsModel = CommsModel()) -> dict:
    """The same W sub-fleets and the same random streams, in this process. Must agree with FleetMP.step."""
    parts = []
    for wid, (nl, fl) in enumerate(_split(n, feeders, workers)):
        parts.append(_local_step(MeterFleet(nl, fl, seed + 1000 * wid), seed, wid, step, hour, f, sun, comms))
    return _merge(parts)


def benchmark(n: int = 1_000_000, feeders: int = 1000, worker_counts=(1, 2, 4), steps: int = 3, comms: CommsModel = CommsModel(), seed: int = 0) -> list[dict]:
    rows = []
    for w in worker_counts:
        with FleetMP(n, feeders, w, seed) as fm:
            fm.step(comms=comms)                                             # warm-up
            res = [fm.step(comms=comms) for _ in range(steps)]
        rows.append({"workers": w, "meters": n, "wall_ms_per_step": round(float(np.mean([r["wall_ms"] for r in res])), 1),
                     "max_worker_cpu_ms": round(float(np.mean([max(r["worker_cpu_ms"]) for r in res])), 1),
                     "sum_worker_cpu_ms": round(float(np.mean([sum(r["worker_cpu_ms"]) for r in res])), 1),
                     "merge_ms": round(float(np.mean([r["merge_ms"] for r in res])), 3), "read_success": round(res[-1]["read_success"], 4),
                     "estimate_error_pct": round(res[-1]["estimate_error_pct"], 3), "raw_error_pct": round(res[-1]["raw_error_pct"], 2),
                     "mem_mb_per_worker": res[-1]["worker_mem_mb"][0]})
    return rows
