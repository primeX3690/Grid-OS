"""Edge filtering: summarise normal data, forward raw data only around anomalies (design note: "Tiered Storage / Edge Filtering").

Per point the filter keeps a ring buffer of the last ``pre`` samples. Normal samples are folded into a per-window summary (count, mean,
min, max, std); a sample is anomalous when it leaves the absolute band, jumps by more than ``max_step`` from the previous sample, or
deviates from a slow EWMA by more than ``k`` robust sigmas. On an anomaly the pre-trigger samples are flushed raw and the point stays in
raw mode until ``quiet`` consecutive normal samples have passed (hysteresis), so the event is delivered with its lead-in and tail.
Measured: reduction factor and the fraction of injected anomaly samples that arrived raw (docs/DOMAINS.md).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass
class Summary:
    point: str
    t0: float
    t1: float
    n: int
    mean: float
    vmin: float
    vmax: float
    std: float


@dataclass
class RawSample:
    point: str
    ts: float
    value: float
    reason: str = ""


@dataclass
class _Pt:
    ring: deque
    n: int = 0
    s: float = 0.0
    s2: float = 0.0
    vmin: float = math.inf
    vmax: float = -math.inf
    t0: float | None = None
    last_t: float = 0.0
    last_v: float | None = None
    ewma: float | None = None
    ewvar: float = 0.0
    raw_mode: bool = False
    quiet_left: int = 0
    seen: int = 0


class EdgeFilter:
    def __init__(self, window_s: float = 60.0, pre: int = 50, quiet: int = 20, k_sigma: float = 6.0, max_step: float | None = None,
                 band: tuple[float, float] | None = None, warmup: int = 30, alpha: float = 0.02, min_sigma: float = 1e-6):
        self.window_s, self.pre, self.quiet, self.k, self.max_step, self.band = window_s, pre, quiet, k_sigma, max_step, band
        self.warmup, self.alpha, self.min_sigma = warmup, alpha, min_sigma
        self.pts: dict[str, _Pt] = {}
        self.in_count = self.raw_out = self.summaries_out = 0

    def _flush_summary(self, name: str, p: _Pt) -> Summary | None:
        if p.n == 0:
            return None
        m = p.s / p.n
        sd = math.sqrt(max(p.s2 / p.n - m * m, 0.0))
        s = Summary(name, p.t0, p.last_t, p.n, m, p.vmin, p.vmax, sd)
        p.n, p.s, p.s2, p.vmin, p.vmax, p.t0 = 0, 0.0, 0.0, math.inf, -math.inf, None
        return s

    def _anomalous(self, p: _Pt, v: float) -> str:
        if self.band and not (self.band[0] <= v <= self.band[1]):
            return "band"
        if self.max_step is not None and p.last_v is not None and abs(v - p.last_v) > self.max_step:
            return "step"
        if p.ewma is not None and p.seen > self.warmup:
            sig = max(math.sqrt(p.ewvar), self.min_sigma)
            if abs(v - p.ewma) > self.k * sig:
                return "deviation"
        return ""

    def push(self, point: str, ts: float, value: float) -> list:
        """Returns the items to transmit upstream for this sample (possibly none)."""
        p = self.pts.get(point)
        if p is None:
            p = self.pts[point] = _Pt(deque(maxlen=self.pre))
        self.in_count += 1
        out: list = []
        why = self._anomalous(p, value)
        if why:
            sm = self._flush_summary(point, p)
            if sm:
                out.append(sm); self.summaries_out += 1
            if not p.raw_mode:                                    # lead-in
                for (t, v) in p.ring:
                    out.append(RawSample(point, t, v, "pre-trigger"))
            p.ring.clear()
            p.raw_mode, p.quiet_left = True, self.quiet
            out.append(RawSample(point, ts, value, why))
        elif p.raw_mode:
            out.append(RawSample(point, ts, value, "tail"))
            p.quiet_left -= 1
            if p.quiet_left <= 0:
                p.raw_mode = False
        else:
            if p.t0 is None:
                p.t0 = ts
            p.n += 1; p.s += value; p.s2 += value * value; p.vmin = min(p.vmin, value); p.vmax = max(p.vmax, value)
            p.ring.append((ts, value))
            if ts - p.t0 >= self.window_s:
                sm = self._flush_summary(point, p)
                if sm:
                    out.append(sm); self.summaries_out += 1
        # slow statistics only learn from normal samples (an event must not drag the baseline with it)
        if not why:
            if p.ewma is None:
                p.ewma = value
            else:
                d = value - p.ewma
                p.ewma += self.alpha * d
                p.ewvar = (1 - self.alpha) * (p.ewvar + self.alpha * d * d)
        p.last_t, p.last_v = ts, value
        p.seen += 1
        self.raw_out += sum(isinstance(o, RawSample) for o in out)
        return out

    def flush(self) -> list:
        out = []
        for name, p in self.pts.items():
            s = self._flush_summary(name, p)
            if s:
                out.append(s); self.summaries_out += 1
        return out

    def reduction(self) -> float:
        sent = self.raw_out + self.summaries_out
        return self.in_count / sent if sent else float("inf")
