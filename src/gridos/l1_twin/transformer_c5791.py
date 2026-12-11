"""IEEE C57.91-2011 clause-7 top-oil / winding hot-spot model (exponential-response form), insulation ageing and loss of life,
a maximum-loading solver for hot climates, and a Dissolved-Gas-Analysis fault classifier (Duval triangle 1 + IEC 60599 ratio method)
that together give a Remaining-Useful-Life estimate and a pre-failure load-relief request.

Notes: constants are typical ONAN distribution/power-transformer values and must be replaced by the unit's heat-run test report.
Oil viscosity temperature correction (Annex G) is not modelled. Insulation life basis is 180,000 h at 110 C hot spot (non-upgraded paper).
DGA zone boundaries follow the IEC 60599 / Duval table; labs differ slightly, so ``duval_zone`` documents its decision order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class C5791:
    d_to_r: float = 55.0               # rated top-oil rise over ambient (K)
    d_h_r: float = 25.0                # rated hot-spot rise over top-oil (K)
    n: float = 0.8                     # oil exponent
    m: float = 0.8                     # winding exponent
    R: float = 4.0                     # load loss / no-load loss at rated
    tau_to_h: float = 3.0              # top-oil time constant (h)
    tau_w_h: float = 0.1               # winding time constant (h)
    life_h: float = 180_000.0
    hs_limit_c: float = 120.0          # normal-life-expectancy loading limit (C57.91 Table 3)


@dataclass
class State:
    d_to: float                        # top-oil rise over ambient (K)
    d_h: float                         # hot-spot rise over top-oil (K)
    loss_of_life_h: float = 0.0        # equivalent hours consumed


def steady(p: C5791, K: float) -> State:
    return State(p.d_to_r * ((K * K * p.R + 1.0) / (p.R + 1.0)) ** p.n, p.d_h_r * K ** (2.0 * p.m))


def faa(theta_h: float) -> float:
    """Ageing acceleration factor (C57.91 eq. 8): 1.0 at 110 C hot spot."""
    return math.exp(15000.0 / 383.0 - 15000.0 / (theta_h + 273.0))


def step(p: C5791, s: State, K: float, ta: float, dt_h: float) -> State:
    u = steady(p, K)
    a = 1.0 - math.exp(-dt_h / p.tau_to_h); b = 1.0 - math.exp(-dt_h / p.tau_w_h)
    d_to = s.d_to + (u.d_to - s.d_to) * a
    d_h = s.d_h + (u.d_h - s.d_h) * b
    return State(d_to, d_h, s.loss_of_life_h + faa(ta + d_to + d_h) * dt_h)


def hot_spot(s: State, ta: float) -> float:
    return ta + s.d_to + s.d_h


def simulate(p: C5791, K, ta, dt_h: float = 0.25, s0: State | None = None) -> dict:
    s = s0 or steady(p, K[0])
    hs = []
    for k, t in zip(K, ta):
        s = step(p, s, k, t, dt_h)
        hs.append(hot_spot(s, t))
    return {"hot_spot_c": hs, "state": s, "peak_hs_c": max(hs), "loss_of_life_pct": 100.0 * s.loss_of_life_h / p.life_h}


def max_loading(p: C5791, ta: float, limit_c: float | None = None) -> float:
    """Largest steady per-unit load K that keeps hot spot <= limit at ambient ta (derating for 50-55 C+ climates)."""
    limit = p.hs_limit_c if limit_c is None else limit_c
    lo, hi = 0.0, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if hot_spot(steady(p, mid), ta) <= limit else (lo, mid)
    return lo


def relief_mva(p: C5791, rating_mva: float, load_mva: float, ta: float, limit_c: float | None = None) -> float:
    """Load (MVA) to transfer away now so the steady hot spot is within limit; 0 if already fine."""
    return max(0.0, load_mva - max_loading(p, ta, limit_c) * rating_mva)


# ---------------------------------------------------------------- DGA
def _pct(ch4, c2h4, c2h2):
    t = ch4 + c2h4 + c2h2
    if t <= 0:
        raise ValueError("no hydrocarbon gas")
    return 100.0 * ch4 / t, 100.0 * c2h4 / t, 100.0 * c2h2 / t


def duval_zone(ch4_ppm: float, c2h4_ppm: float, c2h2_ppm: float) -> str:
    """Duval triangle 1: PD, T1, T2, T3, D1, D2, DT. Decision order documented so a lab's variant can be compared."""
    m, e, a = _pct(ch4_ppm, c2h4_ppm, c2h2_ppm)
    if m >= 98.0:
        return "PD"
    if a < 4.0 and e < 20.0:
        return "T1"
    if a < 4.0 and e < 50.0:
        return "T2"
    if a < 15.0 and e >= 50.0:
        return "T3"
    if a >= 13.0 and e < 23.0:
        return "D1"
    if a >= 13.0 and (e >= 23.0) and (a >= 29.0 or e < 40.0):
        return "D2"
    return "DT"


def rogers_ratio(h2, ch4, c2h6, c2h4, c2h2) -> str:
    """IEC 60599 / Rogers-type three-ratio classification: R1=CH4/H2, R2=C2H2/C2H4, R5=C2H4/C2H6. 'UNDETERMINED' if no row fits."""
    eps = 1e-9
    r1, r2, r5 = ch4 / max(h2, eps), c2h2 / max(c2h4, eps), c2h4 / max(c2h6, eps)
    if r1 < 0.1 and r5 < 0.2:
        return "PD"
    if r2 > 1.0 and 0.1 <= r1 <= 0.5 and r5 > 1.0:
        return "D1"
    if 0.6 <= r2 <= 2.5 and 0.1 <= r1 <= 1.0 and r5 > 2.0:
        return "D2"
    if r2 < 0.1 and r1 > 1.0 and r5 > 4.0:
        return "T3"
    if r2 < 0.1 and r1 > 1.0 and 1.0 <= r5 <= 4.0:
        return "T2"
    if r2 < 0.2 and r1 > 1.0 and r5 < 1.0:
        return "T1"
    return "UNDETERMINED"


SEVERITY = {"PD": 0.3, "T1": 0.3, "T2": 0.6, "T3": 0.85, "D1": 0.8, "D2": 1.0, "DT": 0.9, "UNDETERMINED": 0.4}


def remaining_useful_life(p: C5791, loss_of_life_h: float, future_hs_c: float, dga_fault: str | None = None, c2h2_rate_ppm_day: float = 0.0) -> dict:
    """Insulation-life RUL (years at the expected future hot spot) reduced by DGA severity; an urgent flag for active arcing/overheating."""
    left_h = max(p.life_h - loss_of_life_h, 0.0)
    thermal_y = left_h / max(faa(future_hs_c), 1e-9) / 8760.0
    sev = SEVERITY.get(dga_fault or "", 0.0)
    rul = thermal_y * (1.0 - 0.9 * sev) if dga_fault else thermal_y
    urgent = bool(dga_fault in ("D2", "T3", "D1", "DT") or c2h2_rate_ppm_day > 1.0)
    return {"thermal_rul_years": thermal_y, "rul_years": rul, "urgent": urgent, "dga_fault": dga_fault}
