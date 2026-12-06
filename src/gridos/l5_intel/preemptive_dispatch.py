"""Pre-emptive thermal back-down ahead of a solar surge (design note: predictive sync, zero-waste generation).

A thermal unit cannot follow a solar surge: it has a minimum stable load and a ramp limit. Knowing the surge two hours ahead lets it start ramping down
EARLY, with a fast flexible source (hydro / battery) filling the gap while it does, so that when the sun arrives the unit is already low. This module runs the
same plant two ways on the same day, as rolling-horizon LPs: ``horizon=1`` (reactive: only the present) and ``horizon=H`` (uses the forecast, which may be wrong).
Result measured here: curtailed solar and unserved energy; the "waste goes to zero" claim fails whenever demand minus must-run is below the thermal minimum, and
the LP shows where that happens. Units: MW, 5-minute steps.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Plant:
    thermal_mw: float = 600.0
    thermal_min_frac: float = 0.45
    thermal_ramp_pct_min: float = 1.5
    flex_mw: float = 80.0               # hydro/battery: fast, energy limited
    flex_mwh: float = 120.0
    flex_soc0: float = 0.5
    must_run_mw: float = 150.0          # nuclear / run-of-river: not controllable
    voll: float = 50.0                  # penalty per MWh unserved (relative to curtailment penalty 1.0)
    dt_h: float = 5.0 / 60.0


def _solve_window(pl: Plant, demand, solar, u_prev, soc_prev, wind=None):
    H = len(demand); dt = pl.dt_h
    # variables per step: u (thermal), f (flex, + discharge), c (curtailed solar), s (unserved)  -> 4H
    n = 4 * H
    cost = np.zeros(n)
    cost[2 * H:3 * H] = 1.0; cost[3 * H:4 * H] = pl.voll; cost[0:H] = 1e-4          # tiny cost keeps thermal low when indifferent
    lb = np.zeros(n); ub = np.zeros(n)
    lb[0:H] = pl.thermal_mw * pl.thermal_min_frac; ub[0:H] = pl.thermal_mw
    lb[H:2 * H] = -pl.flex_mw; ub[H:2 * H] = pl.flex_mw
    ub[2 * H:3 * H] = np.maximum(solar, 0); ub[3 * H:4 * H] = 1e9
    A_eq = np.zeros((H, n)); b_eq = np.zeros(H)
    for t in range(H):                                   # u + f + must_run + solar - c + s = demand
        A_eq[t, t] = 1; A_eq[t, H + t] = 1; A_eq[t, 2 * H + t] = -1; A_eq[t, 3 * H + t] = 1
        b_eq[t] = demand[t] - pl.must_run_mw - solar[t]
    rows = []; rhs = []
    r = pl.thermal_mw * pl.thermal_ramp_pct_min / 100.0 * (dt * 60.0)
    for t in range(H):                                   # |u_t - u_{t-1}| <= r
        row = np.zeros(n); row[t] = 1
        if t > 0:
            row[t - 1] = -1; rows.append(row.copy()); rhs.append(r); row[t - 1] = 1; row = -row; row[t] = -1; row[t - 1] = 1
            rows.append(-np.where(np.arange(n) == t, 1.0, 0.0) + np.where(np.arange(n) == t - 1, 1.0, 0.0)); rhs.append(r)
        else:
            rows.append(row.copy()); rhs.append(u_prev + r)
            row2 = np.zeros(n); row2[t] = -1; rows.append(row2); rhs.append(-(u_prev - r))
    # energy: soc_t = soc_prev - sum(f)*dt in [0, flex_mwh]
    for t in range(H):
        row = np.zeros(n); row[H:H + t + 1] = dt
        rows.append(row.copy()); rhs.append(soc_prev)                         # soc >= 0
        rows.append(-row); rhs.append(pl.flex_mwh - soc_prev)                 # soc <= cap
    res = linprog(cost, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=A_eq, b_eq=b_eq, bounds=list(zip(lb, ub)), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    x = res.x
    return x[0], x[H], x[2 * H], x[3 * H]


def run_day(pl: Plant, demand, solar_actual, solar_forecast, horizon: int, u0: float | None = None) -> dict:
    T = len(demand); u = pl.thermal_mw * pl.thermal_min_frac * 1.5 if u0 is None else u0; soc = pl.flex_soc0 * pl.flex_mwh
    out = {k: np.zeros(T) for k in ("u", "f", "c", "s")}
    for t in range(T):
        h = min(horizon, T - t)
        sol = np.concatenate([[solar_actual[t]], solar_forecast[t + 1:t + h]])             # the present is measured, the future is forecast
        ut, ft, ct, st = _solve_window(pl, demand[t:t + h], sol, u, soc)
        u, soc = ut, soc - ft * pl.dt_h
        out["u"][t], out["f"][t], out["c"][t], out["s"][t] = ut, ft, ct, st
    dt = pl.dt_h
    return {"curtailed_mwh": float(out["c"].sum() * dt), "unserved_mwh": float(out["s"].sum() * dt), "thermal_mwh": float(out["u"].sum() * dt),
            "solar_mwh": float(np.sum(solar_actual) * dt), "thermal_trace": out["u"], "curtail_trace": out["c"]}


def sunny_day(peak_mw: float = 500.0, demand_base: float = 650.0, demand_swing: float = 120.0, steps: int = 288, cloud: float = 0.0, seed: int = 0):
    t = np.arange(steps) / steps * 24.0
    solar = np.clip(np.sin(np.pi * (t - 6.0) / 12.0), 0, None) * peak_mw
    rng = np.random.default_rng(seed)
    if cloud > 0:
        solar = solar * np.clip(1 - cloud * np.abs(np.convolve(rng.normal(0, 1, steps), np.ones(6) / 6, mode="same")) * 2, 0.2, 1.0)
    demand = demand_base + demand_swing * np.sin(2 * np.pi * (t - 14.0) / 24.0) - 40 * (t > 22) - 0 * t
    return demand, solar


def curtailment_floor(pl: Plant, demand, solar) -> float:
    """MWh that must be curtailed if the flexible plant absorbed nothing: whenever must-run + thermal minimum + solar exceeds demand. An upper bound for the LP's curtailment (flex storage can absorb part of it)."""
    over = np.maximum(pl.must_run_mw + pl.thermal_mw * pl.thermal_min_frac + np.asarray(solar) - np.asarray(demand), 0.0)
    return float(np.minimum(over, np.asarray(solar)).sum() * pl.dt_h)
