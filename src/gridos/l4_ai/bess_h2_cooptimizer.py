"""Two-stage stochastic LP: commit a day-ahead export schedule, then absorb surplus renewable energy in a BESS and a flexible
load / green-hydrogen electrolyser (and curtail only as last resort) so that deviation penalties and congestion curtailment fall.

Scenarios are P10/P50/P90 generation paths (weights default .25/.5/.25). First-stage variable: committed export s_t (common to all scenarios).
Second stage per scenario: export, BESS charge/discharge/SoC, electrolyser power, curtailment, over/under deviation.
Penalty is asymmetric per-MWh (set to the CERC DSM band rates of ``cerc_dsm`` or the EU imbalance price); price may be <= 0
(negative-price hours), in which case exporting loses money and the electrolyser / BESS soak the surplus. Export is capped each step by
``export_cap_mw`` (feed it the dynamic line rating to couple congestion with dispatch).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


@dataclass(frozen=True)
class Bess:
    mw: float = 20.0
    mwh: float = 80.0
    eta_c: float = 0.95
    eta_d: float = 0.95
    soc0: float = 0.2
    soc_min: float = 0.1
    cycle_cost: float = 3.0           # currency per MWh throughput (degradation)


@dataclass(frozen=True)
class Electrolyser:
    mw: float = 15.0
    min_frac: float = 0.0             # relaxed (no on/off binary): documented limitation
    kwh_per_kg: float = 52.0          # system level, ~50-55 kWh/kg
    h2_value_per_kg: float = 2.5      # currency/kg  (offtake or avoided grey-H2 cost)


def cooptimise(scen_mw: np.ndarray, price: np.ndarray, export_cap_mw: np.ndarray, bess: Bess | None = Bess(), elz: Electrolyser | None = Electrolyser(),
               dt_h: float = 0.25, over_pen: float | np.ndarray = 2000.0, under_pen: float | np.ndarray = 2000.0, weights=(0.25, 0.5, 0.25),
               allow_curtail: bool = True) -> dict:
    S, T = scen_mw.shape
    w = np.asarray(weights, float) / np.sum(weights)
    over = np.broadcast_to(np.asarray(over_pen, float), (T,)); under = np.broadcast_to(np.asarray(under_pen, float), (T,))
    names = ["s", "x", "ch", "dis", "soc", "elz", "cur", "dp", "dn"]
    per = len(names) - 1
    idx = lambda name, sc, t: T + sc * per * T + (names.index(name) - 1) * T + t if name != "s" else t
    nv = T + S * per * T
    c = np.zeros(nv); lb = np.zeros(nv); ub = np.full(nv, np.inf)
    ub[:T] = np.asarray(export_cap_mw, float)
    Aeq = lil_matrix((S * T * 2, nv)); beq = np.zeros(S * T * 2); r = 0
    for sc in range(S):
        for t in range(T):
            x, ch, dis, soc, ez, cu, dp, dn = (idx(n, sc, t) for n in names[1:])
            c[x] -= w[sc] * price[t] * dt_h
            c[dp] += w[sc] * over[t] * dt_h; c[dn] += w[sc] * under[t] * dt_h
            if bess:
                c[ch] += w[sc] * bess.cycle_cost * dt_h; c[dis] += w[sc] * bess.cycle_cost * dt_h
                ub[ch] = bess.mw; ub[dis] = bess.mw; ub[soc] = bess.mwh; lb[soc] = bess.soc_min * bess.mwh
            else:
                ub[ch] = ub[dis] = ub[soc] = 0.0
            if elz:
                ub[ez] = elz.mw; lb[ez] = 0.0
                c[ez] -= w[sc] * elz.h2_value_per_kg * 1000.0 * dt_h / elz.kwh_per_kg       # MWh->kg: 1000 kWh/MWh / kWh_per_kg
            else:
                ub[ez] = 0.0
            ub[cu] = scen_mw[sc, t] if allow_curtail else 0.0
            ub[x] = export_cap_mw[t]
            # energy balance: gen = x + ch - dis + elz + cur
            Aeq[r, x] = 1; Aeq[r, ch] = 1; Aeq[r, dis] = -1; Aeq[r, ez] = 1; Aeq[r, cu] = 1; beq[r] = scen_mw[sc, t]; r += 1
            # deviation: x - s = dp - dn
            Aeq[r, x] = 1; Aeq[r, t] = -1; Aeq[r, dp] = -1; Aeq[r, dn] = 1; r += 1
    # SoC dynamics as equality rows
    A2 = lil_matrix((S * T, nv)); b2 = np.zeros(S * T); k = 0
    for sc in range(S):
        for t in range(T):
            soc, ch, dis = idx("soc", sc, t), idx("ch", sc, t), idx("dis", sc, t)
            A2[k, soc] = 1; A2[k, ch] = -bess.eta_c * dt_h if bess else 0; A2[k, dis] = dt_h / bess.eta_d if bess else 0
            if t == 0:
                b2[k] = (bess.soc0 * bess.mwh) if bess else 0.0
            else:
                A2[k, idx("soc", sc, t - 1)] = -1
            k += 1
    from scipy.sparse import vstack
    Aeq_all = vstack([Aeq.tocsr(), A2.tocsr()]); beq_all = np.r_[beq, b2]
    if bess:                                      # end-of-day SoC >= start so the plan is not just draining the battery
        for sc in range(S):
            lb[idx("soc", sc, T - 1)] = max(lb[idx("soc", sc, T - 1)], bess.soc0 * bess.mwh)
    res = linprog(c, A_eq=Aeq_all, b_eq=beq_all, bounds=list(zip(lb, ub)), method="highs")
    if not res.success:
        raise RuntimeError(f"co-optimiser infeasible: {res.message}")
    v = res.x
    get = lambda name, sc: np.array([v[idx(name, sc, t)] for t in range(T)])
    out = {"cost": float(res.fun), "schedule_mw": v[:T].copy(), "scen": []}
    for sc in range(S):
        out["scen"].append({n: get(n, sc) for n in names[1:]})
    mid = S // 2
    out["expected_dev_mwh"] = float(sum(w[sc] * (get("dp", sc) + get("dn", sc)).sum() * dt_h for sc in range(S)))
    out["expected_curtail_mwh"] = float(sum(w[sc] * get("cur", sc).sum() * dt_h for sc in range(S)))
    out["h2_kg"] = float(sum(w[sc] * get("elz", sc).sum() * dt_h * 1000.0 / elz.kwh_per_kg for sc in range(S))) if elz else 0.0
    out["mid"] = mid
    return out


def baseline_no_flex(scen_mw, price, export_cap_mw, dt_h=0.25, over_pen=2000.0, under_pen=2000.0, weights=(0.25, 0.5, 0.25)) -> dict:
    """Same model without BESS/electrolyser (what a plant without flexibility faces)."""
    return cooptimise(scen_mw, price, export_cap_mw, None, None, dt_h, over_pen, under_pen, weights)


def negative_price_hours(price: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(price) <= 0.0)
