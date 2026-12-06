"""Layer 4 — renewable coordination: ramp smoothing of variable generation.

``RampLimiter`` keeps the *delivered* renewable output inside a ramp-rate limit (MW per minute) while the raw
output of solar/wind jumps.  Down-ramps are covered by storage discharge (until the energy runs out), up-ramps
above the limit charge storage (until it is full) and then curtail.  Per step the books balance exactly:

    raw = delivered + charge - discharge + curtailed
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SmoothResult:
    delivered: np.ndarray
    charge: np.ndarray
    discharge: np.ndarray
    curtailed: np.ndarray
    soc_mwh: np.ndarray
    raw_max_ramp_mw_min: float
    out_max_ramp_mw_min: float

    def balance_error(self, raw: np.ndarray) -> float:
        return float(np.max(np.abs(raw - (self.delivered + self.charge - self.discharge + self.curtailed))))


@dataclass
class RampLimiter:
    limit_mw_min: float = 10.0
    storage_mw: float = 20.0
    storage_mwh: float = 10.0
    soc0_mwh: float = 5.0
    eff: float = 0.95                  # one-way

    def run(self, raw: np.ndarray, dt_s: float = 1.0) -> SmoothResult:
        n = len(raw)
        out, ch, dis, cur, soc = (np.zeros(n) for _ in range(5))
        lim = self.limit_mw_min / 60.0 * dt_s
        e = self.soc0_mwh
        prev = raw[0]
        out[0] = raw[0]; soc[0] = e
        for i in range(1, n):
            lo, hi = prev - lim, prev + lim
            tgt = min(max(raw[i], lo), hi)
            if raw[i] < lo:                                    # supply short of the allowed trajectory -> discharge
                want = tgt - raw[i]
                p = min(want, self.storage_mw, e * 3600.0 / dt_s * self.eff)
                dis[i] = p
                e -= p * dt_s / 3600.0 / self.eff
                tgt = raw[i] + p
            elif raw[i] > hi:                                  # excess above the allowed trajectory -> charge, then curtail
                ex = raw[i] - tgt
                room = (self.storage_mwh - e) * 3600.0 / dt_s / self.eff
                p = min(ex, self.storage_mw, room)
                ch[i] = p
                e += p * dt_s / 3600.0 * self.eff
                cur[i] = ex - p
            out[i] = tgt
            soc[i] = e
            prev = tgt
        ramp = lambda x: float(np.max(np.abs(np.diff(x))) * 60.0 / dt_s) if len(x) > 1 else 0.0
        return SmoothResult(out, ch, dis, cur, soc, ramp(raw), ramp(out))
