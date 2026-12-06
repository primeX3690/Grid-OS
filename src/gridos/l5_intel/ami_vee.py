"""Validation, estimation and editing (VEE) of smart-meter intervals, and alignment with SCADA, for energy-balance analytics (centralised core).

Meters report energy per interval (typically 15 min) over slow, lossy links; SCADA reports power every few seconds. Before any balance:
  validate  -> negative, above the physical maximum, or stuck (the same value many intervals in a row) become gaps flagged "invalid";
  estimate  -> a gap of up to ``max_interp`` intervals is linearly interpolated; a longer one is filled from the same time of day on earlier days (profile),
               every filled value flagged "estimated";
  align     -> SCADA kW is integrated to kWh per meter interval so the feeder and the meters are compared over the SAME windows;
  gate      -> an interval whose estimated share exceeds ``max_est_frac`` is excluded from theft analytics (its residual would measure the estimator, not the grid).
"""
from __future__ import annotations

import numpy as np


def validate(kwh: np.ndarray, max_kwh: float, stuck_n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    x = np.array(kwh, float); flag = np.zeros(len(x), dtype="<U9")
    bad = ~np.isfinite(x) | (x < 0) | (x > max_kwh)
    run = 1
    for i in range(1, len(x)):                                           # stuck value
        run = run + 1 if (np.isfinite(x[i]) and x[i] == x[i - 1] and x[i] > 0) else 1
        if run >= stuck_n:
            bad[i - run + 1:i + 1] = True
    x[bad] = np.nan; flag[bad] = "invalid"
    return x, flag


def estimate(x: np.ndarray, flag: np.ndarray, per_day: int = 96, max_interp: int = 4) -> tuple[np.ndarray, np.ndarray]:
    x = x.copy(); flag = flag.copy(); n = len(x); i = 0
    while i < n:
        if np.isnan(x[i]):
            j = i
            while j < n and np.isnan(x[j]):
                j += 1
            L = j - i
            if L <= max_interp and i > 0 and j < n:
                x[i:j] = np.interp(np.arange(i, j), [i - 1, j], [x[i - 1], x[j]])
            else:
                for k in range(i, j):
                    prev = [x[k - d * per_day] for d in range(1, 8) if k - d * per_day >= 0 and not np.isnan(x[k - d * per_day]) and flag[k - d * per_day] != "estimated"]
                    x[k] = float(np.mean(prev)) if prev else (x[i - 1] if i > 0 else 0.0)
            flag[i:j] = "estimated"
            i = j
        else:
            i += 1
    return x, flag


def align_scada_kw(kw: np.ndarray, dt_s: float, interval_s: float = 900.0) -> np.ndarray:
    per = int(round(interval_s / dt_s)); n = len(kw) // per
    return np.asarray(kw[:n * per], float).reshape(n, per).sum(axis=1) * dt_s / 3600.0


def usable_mask(flag: np.ndarray, window: int = 4, max_est_frac: float = 0.25) -> np.ndarray:
    """True where the surrounding window has few enough estimated/invalid intervals for the interval to enter a balance."""
    bad = (flag == "estimated") | (flag == "invalid")
    k = np.ones(window) / window
    frac = np.convolve(bad.astype(float), k, mode="same")
    return frac <= max_est_frac


def quality_report(flag: np.ndarray) -> dict:
    n = len(flag)
    return {"intervals": n, "good_pct": 100.0 * float(np.sum(flag == "")) / n if n else 0.0, "estimated_pct": 100.0 * float(np.sum(flag == "estimated")) / n if n else 0.0,
            "invalid_pct": 100.0 * float(np.sum(flag == "invalid")) / n if n else 0.0}
