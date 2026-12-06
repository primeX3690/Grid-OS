"""Scale proof — vectorized smart-meter fleet with edge-native sharding.

Each *shard* models one edge device (feeder/substation controller) that owns a
contiguous slice of meters, computes demand / flexible response / anomaly flags
locally, and exports only a few aggregates. The central layer therefore merges
S aggregates regardless of how many meters exist: central cost ~ O(S), not O(N).
Measured numbers come from `benchmark()` (single process, CPU numpy).
"""
from __future__ import annotations

import time

import numpy as np


class MeterFleet:
    def __init__(self, n: int, shards: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n, self.shards = n, shards
        self.base = rng.lognormal(np.log(0.6), 0.6, n).astype(np.float32)               # kW
        self.flex = ((rng.random(n) < 0.35) * rng.uniform(0.2, 0.6, n)).astype(np.float32)
        self.solar = ((rng.random(n) < 0.15) * rng.uniform(1, 5, n)).astype(np.float32)
        self.shard = (np.arange(n, dtype=np.int64) * shards // n).astype(np.int32)       # contiguous edge slices
        edges = np.searchsorted(self.shard, np.arange(shards + 1))
        self.slices = [slice(int(edges[i]), int(edges[i + 1])) for i in range(shards)]
        self.spoofed = np.zeros(n, dtype=bool)
        self.noise = rng.normal(1.0, 0.06, n).astype(np.float32)           # persistent metering error
        self.model_err = rng.normal(1.0, 0.10, n).astype(np.float32)       # edge baseline-model error

    @staticmethod
    def _shape(hour: float) -> float:
        return 0.75 + 0.25 * np.exp(-((hour - 20) / 3) ** 2) + 0.12 * np.exp(-((hour - 13) / 3) ** 2)

    def _expected(self, hour: float, f_hz: float, sl: slice = slice(None)) -> np.ndarray:
        response = np.clip((49.9 - f_hz) / 0.4, 0.0, 1.0)         # flexible loads (EV/AC) shed under low frequency
        return self.base[sl] * self._shape(hour) * (1.0 - self.flex[sl] * response)

    def gross_kw(self, hour: float, f_hz: float, sl: slice = slice(None)) -> np.ndarray:
        g = self._expected(hour, f_hz, sl) * self.noise[sl]
        return np.where(self.spoofed[sl], g * 6.0, g)               # injected false-data meters

    def meter_kw(self, hour: float, f_hz: float, sun: float, sl: slice = slice(None)) -> np.ndarray:
        return self.gross_kw(hour, f_hz, sl) - self.solar[sl] * sun

    def step(self, hour: float, f_hz: float, sun: float) -> np.ndarray:
        """Fleet-wide per-shard net load (kW) via one weighted bincount."""
        return np.bincount(self.shard, weights=self.meter_kw(hour, f_hz, sun), minlength=self.shards)

    def anomalies(self, hour: float, f_hz: float, lo: float = 0.4, hi: float = 2.5) -> np.ndarray:
        """Edge-side check of every meter against its own learned baseline (ratio test, vectorized)."""
        ratio = self.gross_kw(hour, f_hz) / (self._expected(hour, f_hz) * self.model_err)
        return (ratio > hi) | (ratio < lo)

    @property
    def memory_mb(self) -> float:
        return sum(a.nbytes for a in (self.base, self.flex, self.solar, self.shard, self.spoofed, self.noise, self.model_err)) / 1e6


def benchmark(n: int = 1_000_000, shards: int = 1000, steps: int = 10, seed: int = 0) -> dict:
    fleet = MeterFleet(n, shards, seed)
    hour, f, sun = 19.0, 50.0, 0.0
    fleet.step(hour, f, sun)                                    # warm-up
    t0 = time.perf_counter()
    for _ in range(steps):
        agg = fleet.step(hour, f, sun)
    fleet_ms = (time.perf_counter() - t0) / steps * 1e3
    # edge-device cost: one shard computing its own slice
    t0 = time.perf_counter()
    for _ in range(steps):
        fleet.meter_kw(hour, f, sun, fleet.slices[0]).sum()
    shard_ms = (time.perf_counter() - t0) / steps * 1e3
    # central cost: merging shard aggregates
    t0 = time.perf_counter()
    for _ in range(200):
        total = float(agg.sum())
    central_ms = (time.perf_counter() - t0) / 200 * 1e3
    dense_total = float(fleet.meter_kw(hour, f, sun).astype(np.float64).sum())
    exact = abs(total - dense_total) / max(abs(dense_total), 1e-9) < 1e-5
    # frequency response of the flexible fleet
    flex_mw = (fleet.step(hour, 50.0, sun).sum() - fleet.step(hour, 49.6, sun).sum()) / 1e3
    # anomaly detection on injected false-data meters
    rng = np.random.default_rng(seed + 1)
    bad = rng.choice(n, size=max(10, n // 1000), replace=False)
    fleet.spoofed[bad] = True
    t0 = time.perf_counter()
    flags = fleet.anomalies(hour, f)
    anom_ms = (time.perf_counter() - t0) * 1e3
    tp = int(flags[bad].sum()); fp = int(flags.sum()) - tp
    return {"meters": n, "shards": shards, "meters_per_shard": n // shards,
            "fleet_step_ms": round(fleet_ms, 2), "meters_per_second": int(n / (fleet_ms / 1e3)),
            "edge_shard_step_ms": round(shard_ms, 3), "central_merge_ms": round(central_ms, 4),
            "aggregation_exact": exact, "flex_response_mw_at_49_6hz": round(float(flex_mw), 1),
            "anomaly_scan_ms": round(anom_ms, 1), "anomaly_recall": round(tp / len(bad), 3),
            "anomaly_false_positives": fp, "memory_mb": round(fleet.memory_mb, 1)}


def scaling_table(sizes=(100_000, 1_000_000, 5_000_000), shards: int = 1000) -> list[dict]:
    return [benchmark(n, shards, steps=5) for n in sizes]
