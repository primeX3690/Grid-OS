"""Look-ahead screening: project the next 10 minutes to hours on the network model and report voltage dips and overloads.

``screen`` runs the AC power flow at each look-ahead step with the load scaled by a forecast trajectory (and optionally a branch outage),
and reports the first step at which a bus voltage leaves its band, a branch exceeds its RATE_A, or the power flow fails to converge
(treated as a voltage-collapse warning), plus how many AC solves per second the host sustained (the "calculations per second" of the design
note is measured, not asserted). Quasi-steady: no dynamics between steps.
"""
from __future__ import annotations

import time

import numpy as np

from gridos.l1_twin.powerflow import BR_STATUS, Network, ac_power_flow


def screen(net: Network, load_scale, step_min: float = 10.0, vmin: float = 0.95, vmax: float = 1.07, outage: int | None = None) -> dict:
    steps = []; first_v = first_o = first_nc = None; t0 = time.perf_counter()
    base = net.copy()
    if outage is not None:
        base.branch[outage, BR_STATUS] = 0.0
    for i, k in enumerate(load_scale):
        minute = (i + 1) * step_min
        try:
            r = ac_power_flow(base.scale_load(float(k)))
        except Exception:
            r = None
        if r is None or not r.converged:
            steps.append({"minute": minute, "converged": False})
            first_nc = first_nc or minute; first_v = first_v or minute
            continue
        load_pct = float(np.nanmax(r.loading_pct)) if np.isfinite(r.loading_pct).any() else float("nan")
        row = {"minute": minute, "converged": True, "min_v": float(r.vm.min()), "max_v": float(r.vm.max()), "max_loading_pct": load_pct, "loss_mw": float(r.loss_mw)}
        steps.append(row)
        if first_v is None and (row["min_v"] < vmin or row["max_v"] > vmax):
            first_v = minute
        if first_o is None and load_pct > 100.0:
            first_o = minute
    dt = time.perf_counter() - t0
    return {"steps": steps, "first_voltage_violation_min": first_v, "first_overload_min": first_o, "first_nonconvergence_min": first_nc,
            "ac_solves": len(steps), "solves_per_s": len(steps) / dt if dt > 0 else float("inf")}
