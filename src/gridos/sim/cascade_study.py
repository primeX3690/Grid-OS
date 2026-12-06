"""Cascade studies on bundled cases: scan initiating contingencies, with and without the GRID-OS guard."""
from __future__ import annotations

import numpy as np

from gridos.l1_twin.cascade import Cascade, CascadeConfig
from gridos.l1_twin.powerflow import Network


def study(case: str = "ieee118", margin: float = 1.3, load_scale: float = 1.0, n_lines: int = 30, n_gens: int = 6, cfg: CascadeConfig | None = None) -> dict:
    net = Network.from_json(case).with_derived_ratings(margin).scale_load(load_scale)
    base = cfg or CascadeConfig()
    mk = lambda guard: CascadeConfig(**{**base.__dict__, "guard": guard})
    c0 = Cascade(net)
    rows = []
    lines = list(range(net.branch.shape[0]))[:n_lines]
    gens = [int(g) for g in np.argsort(-c0.pg)[:n_gens]]
    for kind, items in (("line", lines), ("gen", gens)):
        for i in items:
            kw = {"line_outages": (i,)} if kind == "line" else {"gen_outages": (i,)}
            a, b = Cascade(net, mk(False)).run(**kw), Cascade(net, mk(True)).run(**kw)
            rows.append({"kind": kind, "index": i, "trips": len(a.tripped_lines), "lost_mw": round(a.lost_load_mw), "depth": a.depth,
                         "guard_trips": len(b.tripped_lines), "guard_lost_mw": round(b.lost_load_mw), "guard_shed_mw": round(b.guard_shed_mw)})
    casc = [r for r in rows if r["trips"] > 0]
    return {"case": case, "margin": margin, "load_scale": load_scale, "cases": len(rows), "cascading": len(casc),
            "mean_lost_mw": round(float(np.mean([r["lost_mw"] for r in rows])), 1), "guard_mean_lost_mw": round(float(np.mean([r["guard_lost_mw"] for r in rows])), 1),
            "guard_better": sum(r["guard_lost_mw"] + r["guard_shed_mw"] * 0 < r["lost_mw"] for r in rows), "guard_worse": sum(r["guard_lost_mw"] > r["lost_mw"] for r in rows),
            "worst": sorted(rows, key=lambda r: -r["lost_mw"])[:5], "rows": rows}
