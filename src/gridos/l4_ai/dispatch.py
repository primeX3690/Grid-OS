"""Layer 4 — economic dispatch (merit order) and LP storage scheduling."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Battery


def merit_order_dispatch(area: Area, demand_mw: float | None = None) -> dict:
    """Renewables at availability, then sync units by marginal cost within [p_min, p_max]."""
    demand = area.nominal_load_mw if demand_mw is None else demand_mw
    renewables = [g for g in area.generators if g.online and not g.synchronous]
    ren_avail = sum(g.p_max * g.avail for g in renewables)
    units = sorted([g for g in area.generators if g.online and g.synchronous], key=lambda g: g.marginal_cost)
    must_run = sum(g.p_min for g in units)                 # keeps inertia online
    ren_limit = max(demand - must_run, 0.0)
    factor = min(1.0, ren_limit / ren_avail) if ren_avail > 0 else 1.0
    for g in renewables:
        g.curtail = factor
    ren = ren_avail * factor
    residual = max(demand - ren, 0.0)
    cost = 0.0
    for g in units:                                  # must-run floor first, then climb the merit order
        g.p_set = g.p_min
        cost += g.p_min * g.marginal_cost
    left = residual - must_run
    for g in units:
        add = min(g.p_max - g.p_min, max(left, 0.0))
        g.p_set += add
        left -= add
        cost += add * g.marginal_cost
    return {"renewable_mw": ren, "residual_mw": residual, "unserved_mw": max(left, 0.0),
            "curtailed_mw": ren_avail - ren, "cost_per_h": cost}


def plan_storage(battery: Battery, price: np.ndarray, dt_h: float = 1.0, soc0: float | None = None,
                 cycle_cost: float = 2.0) -> dict:
    """Maximize arbitrage revenue subject to power/SoC/efficiency limits (LP, HiGHS)."""
    n = len(price)
    eta = battery.eff_rt ** 0.5
    soc0 = battery.soc if soc0 is None else soc0
    # x = [c(0..n-1), d(0..n-1), s(1..n)]
    cost = np.concatenate([price * dt_h + cycle_cost * dt_h, -price * dt_h + cycle_cost * dt_h, np.zeros(n)])
    A_eq = np.zeros((n, 3 * n)); b_eq = np.zeros(n)
    for t in range(n):
        A_eq[t, 2 * n + t] = 1.0
        if t > 0:
            A_eq[t, 2 * n + t - 1] = -1.0
        A_eq[t, t] = -eta * dt_h / battery.e_cap_mwh
        A_eq[t, n + t] = dt_h / (eta * battery.e_cap_mwh)
        b_eq[t] = soc0 if t == 0 else 0.0
    bounds = [(0, battery.p_max)] * (2 * n) + [(battery.soc_min, battery.soc_max)] * n
    r = linprog(cost, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    c, d, s = r.x[:n], r.x[n:2 * n], r.x[2 * n:]
    return {"charge_mw": c, "discharge_mw": d, "soc": s, "net_revenue": -r.fun}
