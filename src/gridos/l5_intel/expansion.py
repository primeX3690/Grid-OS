"""Macro grid-expansion planning (design note, Layer 5): a least-cost capacity LP on two nodes, with demand-growth scenarios.

Node A holds the solar resource, node B the demand and an existing gas fleet. Decisions: solar MW at A, line MW A->B, battery MW/MWh at B. Operation over two
typical 24 h days (a sunny and a cloudy one) weighted by days per year; costs are annuities plus fuel plus a value of lost load. All cost and profile numbers
are ILLUSTRATIVE defaults (arguments); the LP is exact for what it models and the point is the structure (how the line and the battery trade against each other
as demand grows), not a forecast for a real system. The bus-level policy study of ``policy_sim`` is the detailed counterpart.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Costs:
    solar_per_mw_y: float = 55_000.0          # annuity, currency units
    line_per_mw_y: float = 28_000.0
    batt_per_mw_y: float = 30_000.0
    batt_per_mwh_y: float = 22_000.0
    gas_fuel_per_mwh: float = 65.0
    voll_per_mwh: float = 2_500.0
    batt_eta: float = 0.92                    # one way


def _profiles():
    h = np.arange(24)
    sun = np.clip(np.sin(np.pi * (h - 6) / 12.0), 0, None)
    return {"sunny": (sun, 0.65), "cloudy": (0.35 * sun, 0.35)}


def plan(peak_demand_mw: float = 1000.0, growth: float = 0.0, gas_mw: float = 600.0, c: Costs | None = None, line_loss: float = 0.03) -> dict:
    c = c or Costs(); prof = _profiles(); h = np.arange(24)
    load_shape = 0.75 + 0.25 * np.sin(2 * np.pi * (h - 14) / 24.0)
    dem = peak_demand_mw * (1 + growth) * load_shape
    # variable layout: [S, L, Pb, Eb] + per day-hour [g, f, ch, dis, soc, u, curt]
    nh = 24 * len(prof); K = 7; n = 4 + nh * K
    idx = lambda d, t, k: 4 + (d * 24 + t) * K + k
    cost = np.zeros(n); cost[0] = c.solar_per_mw_y; cost[1] = c.line_per_mw_y; cost[2] = c.batt_per_mw_y; cost[3] = c.batt_per_mwh_y
    A_eq = []; b_eq = []; A_ub = []; b_ub = []; bounds = [(0, None)] * n
    for d, (name, (sun, w)) in enumerate(prof.items()):
        days = 365.0 * w
        for t in range(24):
            cost[idx(d, t, 0)] = days * c.gas_fuel_per_mwh; cost[idx(d, t, 5)] = days * c.voll_per_mwh
            bounds[idx(d, t, 0)] = (0, gas_mw)
            # B balance: g + f*(1-loss) + dis - ch + u = dem
            r = np.zeros(n); r[idx(d, t, 0)] = 1; r[idx(d, t, 1)] = 1 - line_loss; r[idx(d, t, 3)] = 1; r[idx(d, t, 2)] = -1; r[idx(d, t, 5)] = 1
            A_eq.append(r); b_eq.append(dem[t])
            # A: f + curt = S * sun
            r = np.zeros(n); r[idx(d, t, 1)] = 1; r[idx(d, t, 6)] = 1; r[0] = -sun[t]
            A_eq.append(r); b_eq.append(0.0)
            r = np.zeros(n); r[idx(d, t, 1)] = 1; r[1] = -1; A_ub.append(r); b_ub.append(0.0)         # f <= L
            r = np.zeros(n); r[idx(d, t, 2)] = 1; r[2] = -1; A_ub.append(r); b_ub.append(0.0)         # ch <= Pb
            r = np.zeros(n); r[idx(d, t, 3)] = 1; r[2] = -1; A_ub.append(r); b_ub.append(0.0)         # dis <= Pb
            r = np.zeros(n); r[idx(d, t, 4)] = 1; r[3] = -1; A_ub.append(r); b_ub.append(0.0)         # soc <= Eb
            prev = idx(d, (t - 1) % 24, 4)                                                              # cyclic soc
            r = np.zeros(n); r[idx(d, t, 4)] = 1; r[prev] -= 1; r[idx(d, t, 2)] = -c.batt_eta; r[idx(d, t, 3)] = 1 / c.batt_eta
            A_eq.append(r); b_eq.append(0.0)
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    x = res.x
    unserved = sum(365.0 * w * sum(x[idx(d, t, 5)] for t in range(24)) for d, (_, (_, w)) in enumerate(prof.items()))
    gas = sum(365.0 * w * sum(x[idx(d, t, 0)] for t in range(24)) for d, (_, (_, w)) in enumerate(prof.items()))
    curt = sum(365.0 * w * sum(x[idx(d, t, 6)] for t in range(24)) for d, (_, (_, w)) in enumerate(prof.items()))
    return {"growth": growth, "solar_mw": float(x[0]), "line_mw": float(x[1]), "battery_mw": float(x[2]), "battery_mwh": float(x[3]), "annual_cost": float(res.fun), "gas_mwh_y": float(gas),
            "unserved_mwh_y": float(unserved), "curtailed_mwh_y": float(curt), "demand_mwh_y": float(sum(365.0 * w * dem.sum() for _, (_, w) in prof.items()))}
