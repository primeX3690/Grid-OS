"""39-bus New England grid in the cascade simulator: every single-branch and single-unit initiating event, with and without the GRID-OS guard.

`rating_case`: 'sized' = the N-1-sized 1200-1600 MVA ratings of the case, 'derived' = the v0.7 style ratings (1.25 x base-case flow, which carry no N-1 headroom), 'derated' =
sized ratings x `derate` (hot-day / conductor sag stress). Lost load that comes from a radial unit or spur being isolated is reported separately from cascading line trips
(`trips`): the first is a topology fact, the second is what the guard is for.
"""
from __future__ import annotations

import numpy as np

from gridos.l1_twin import ne39
from gridos.l1_twin.cascade import Cascade, CascadeConfig
from gridos.l1_twin.powerflow import RATE_A, RATE_B, RATE_C


def study(rating_case: str = "sized", load_scale: float = 1.0, derate: float = 0.75, margin: float = 1.25, cfg: CascadeConfig | None = None, lines: bool = True, gens: bool = True) -> dict:
    net = ne39.load()
    if rating_case == "derived":
        net = net.with_derived_ratings(margin)
    elif rating_case == "derated":
        for c in (RATE_A, RATE_B, RATE_C):
            net.branch[:, c] *= derate
    elif rating_case != "sized":
        raise ValueError(rating_case)
    net = net.scale_load(load_scale)
    base = cfg or CascadeConfig()
    mk = lambda guard: CascadeConfig(**{**base.__dict__, "guard": guard})
    rows = []
    items = [("line", i) for i in range(net.branch.shape[0])] if lines else []
    items += [("gen", g) for g in range(net.gen.shape[0])] if gens else []
    for kind, i in items:
        kw = {"line_outages": (i,)} if kind == "line" else {"gen_outages": (i,)}
        a, b = Cascade(net, mk(False)).run(**kw), Cascade(net, mk(True)).run(**kw)
        rows.append({"kind": kind, "index": i, "trips": len(a.tripped_lines), "lost_mw": float(a.lost_load_mw), "depth": a.depth, "guard_trips": len(b.tripped_lines),
                     "guard_lost_mw": float(b.lost_load_mw), "guard_shed_mw": float(b.guard_shed_mw)})
    casc = [r for r in rows if r["trips"] > 0]
    return {"rating_case": rating_case, "load_scale": load_scale, "cases": len(rows), "cascading_without_guard": len(casc), "cascading_with_guard": sum(r["guard_trips"] > 0 for r in rows),
            "mean_lost_mw": round(float(np.mean([r["lost_mw"] for r in rows])), 1), "guard_mean_lost_mw": round(float(np.mean([r["guard_lost_mw"] for r in rows])), 1),
            "worst_lost_mw": round(max(r["lost_mw"] for r in rows)), "guard_better": sum(r["guard_lost_mw"] < r["lost_mw"] - 1e-6 for r in rows), "guard_worse": sum(r["guard_lost_mw"] > r["lost_mw"] + 1e-6 for r in rows),
            "worst": sorted(rows, key=lambda r: -r["lost_mw"])[:5], "rows": rows}


def n2_voltage_followup(pairs: list | None = None, k_step: float = 0.05, k_max: float = 1.40, cfg: CascadeConfig | None = None) -> dict:
    """Time-domain (event-driven RMS cascade model) follow-up of the AC N-2 voltage cases on the 39-bus grid.

    `ne39.n2_ac` finds pairs whose post-contingency power flow is stable-looking but weak on voltage (or does not converge) and which the DC screen cannot see. A snapshot is not an
    outcome, so for each pair this runs the cascade simulator from the double outage (thermal timers, islanding, governors/UFLS, under-voltage generator trips, voltage collapse = island
    blackout) and reports: the post-contingency snapshot (converged, min voltage and where), the loadability margin against the intact grid, the event chain at the study load, and
    `first_cascade_k`, the smallest uniform load multiplier (steps of `k_step` up to `k_max`) at which the same double outage starts losing load.
    Limits (same as the cascade model): quasi-steady states between protection events, no load recovery / OLTC dynamics, no reactive-limit tripping beyond the under-voltage rule,
    divergence of the power flow is treated as voltage collapse of that island.
    """
    from gridos.l1_twin.powerflow import BR_STATUS, F_BUS, T_BUS, PowerFlowError, ac_power_flow, loadability_margin
    net = ne39.load()
    if pairs is None:
        pairs = ne39.n2_ac(net, backend="serial")["ac_violations_missed_by_dc"]
    base_margin = loadability_margin(net)
    rows = []
    for p in pairs:
        p = tuple(int(x) for x in p)
        c = net.copy(); c.branch[list(p), BR_STATUS] = 0
        snap = {"converged": True, "min_vm": None, "min_vm_bus": None}
        try:
            r = ac_power_flow(c)
            snap = {"converged": bool(r.converged), "min_vm": round(float(r.min_vm), 3), "min_vm_bus": int(c.bus[int(np.argmin(r.vm)), 0])}
            margin = loadability_margin(c)
        except PowerFlowError:
            snap["converged"] = False
            margin = {"secure_k": None, "collapse_k": None}
        res = Cascade(net, cfg or CascadeConfig()).run(line_outages=p)
        first_k = None
        k = 1.0
        while k <= k_max + 1e-9:
            rk = Cascade(net.scale_load(k), cfg or CascadeConfig()).run(line_outages=p)
            if rk.lost_load_mw > 1e-6 or rk.tripped_lines or rk.tripped_gens:
                first_k = round(k, 3)
                break
            k = round(k + k_step, 6)
        rows.append({"pair": p, "lines": [(int(net.branch[i, F_BUS]), int(net.branch[i, T_BUS])) for i in p], "snapshot": snap, "margin": margin,
                     "cascade": {"lost_mw": float(res.lost_load_mw), "line_trips": len(res.tripped_lines), "gen_trips": len(res.tripped_gens), "depth": res.depth,
                                 "end_t_s": float(res.events[-1]["t"]) if res.events else 0.0, "chain": res.chain()},
                     "first_cascade_k": first_k})
    return {"base_margin": base_margin, "pairs": rows, "collapse_cases": [r["pair"] for r in rows if not r["snapshot"]["converged"]],
            "stable_cases": [r["pair"] for r in rows if r["cascade"]["lost_mw"] <= 1e-6]}
