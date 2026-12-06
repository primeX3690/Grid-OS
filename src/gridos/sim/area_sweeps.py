"""Sweeps on the user's area-level data: (1) ramp-rate / unit-size / line-impedance sensitivity, (2) contingency sweep over every
unit, every area and every time, (3) a *hypothesis* for a combined risk score (utilisation + line loading).

Everything here runs adequacy_demo.run() unchanged — the sweeps only vary its inputs. Unit sizes, ramp rates and line impedances are
NOT in the user's data; the sweeps show which of those assumptions the conclusions depend on.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from gridos.l1_twin.gridspec_v2 import adequacy_report, load_area_spec, load_area_timeline
from . import adequacy_demo as AD

DEFAULT_RAMPS = (10.0, 25.0, 50.0, 100.0, 200.0)             # MW/s per unit
DEFAULT_UNITS = (100.0, 150.0, 200.0, 300.0, 400.0)         # MW nameplate (derated x0.70)
DEFAULT_X = (0.01, 0.03, 0.06, 0.10, 0.20)                  # pu on 100 MVA


def _metrics(r: dict) -> dict:
    return {"nadir_hz": round(r["nadir_hz"], 3), "ufls_mw": round(r["ufls_shed_mw"]), "guard_mw": round(r["guard_shed_mw"]),
            "shed_total_mw": round(r["ufls_shed_mw"] + r["guard_shed_mw"]), "max_line_pct": round(r["max_line_pct"], 1),
            "line_trips": sum(e[1] == "LINE_TRIP" for e in r["events"]), "gen_trips": len(r["gen_trips"]), "blackout": list(r["blackout"]),
            "critical_shed_mw": round(r["critical_shed_mw"]),
            # all demand still disconnected at the end: UFLS + guard sheds not yet restored + load of any blacked-out area
            "unserved_end_mw": round(float(sum(b.p_mw for a in r["areas"].values() for b in a.loads if not b.connected))),
            # time-integral of disconnected demand over the run (MW·s): the end-state number can hide a long outage that was restored late
            "unserved_mws": round(float(r["unserved_mws"]))}


def _pair(**kw) -> dict:
    none, gos = AD.run(**kw), AD.run(guard=True, **kw)
    return {"no_automation": _metrics(none), "grid_os": _metrics(gos)}


def parameter_sweep(ramps=DEFAULT_RAMPS, unit_sizes=DEFAULT_UNITS, xs=DEFAULT_X) -> dict:
    """One-at-a-time sweeps around the baseline (200 MW units, 50 MW/s, x = 0.03 pu) plus a ramp x unit-size grid."""
    out = {"ramp_mw_s": [], "unit_size_mw": [], "line_x_pu": [], "grid_ramp_x_unit": []}
    for v in ramps:
        out["ramp_mw_s"].append({"value": v, **_pair(ass_overrides={"unit_ramp_mw_s": v})})
    for v in unit_sizes:
        out["unit_size_mw"].append({"value": v, **_pair(ass_overrides={"unit_size_mw_nameplate": v})})
    for v in xs:
        out["line_x_pu"].append({"value": v, **_pair(ass_overrides={"line_x_pu": v})})
    for u in unit_sizes:
        for rr in ramps:
            p = _pair(ass_overrides={"unit_size_mw_nameplate": u, "unit_ramp_mw_s": rr})
            out["grid_ramp_x_unit"].append({"unit_size_mw": u, "ramp_mw_s": rr, "grid_os_shed_mw": p["grid_os"]["shed_total_mw"],
                                            "none_shed_mw": p["no_automation"]["shed_total_mw"], "grid_os_nadir_hz": p["grid_os"]["nadir_hz"]})
    for k in ("ramp_mw_s", "unit_size_mw", "line_x_pu"):       # where does the guard cost more than doing nothing? (reported, not assumed)
        out[f"{k}_grid_os_worse_at"] = [r["value"] for r in out[k] if r["grid_os"]["unserved_end_mw"] > r["no_automation"]["unserved_end_mw"]]
    out["line_impedance_matters"] = len({r["no_automation"]["max_line_pct"] for r in out["line_x_pu"]}) > 1
    return out


def contingency_sweep(times=(0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0), include_area_loss: bool = True, guard: bool = True,
                      ass_overrides: dict | None = None) -> dict:
    """Loss of every single unit in every area at every time in `times`, plus (optionally) whole-area generation loss.
    Demand replays the CSV until 2 s and is held after that (hold_demand_after_s), so times > 2 s are post-peak."""
    spec = load_area_spec()
    ov = ass_overrides or {}
    unit_nom = {**AD.load_assumptions_v2(), **ov}["unit_size_mw_nameplate"]
    rows, mult = [], spec.multiplier
    for a in spec.areas:
        n_units = int(np.ceil(a["total_generation_capacity_mw"] / unit_nom - 1e-9))
        targets = [(f"{a['name']}-u{u}", u) for u in range(n_units)] + ([(f"{a['name']}-ALL", "ALL")] if include_area_loss else [])
        for label, sel in targets:
            for t in times:
                kw = {"cont_override": {"area": a["area_id"], "unit": sel, "time_s": t}, "ass_overrides": ov or None}
                none = AD.run(**kw)
                row = {"area": a["name"], "unit": label, "time_s": t, "no_automation": _metrics(none)}
                if guard:
                    row["grid_os"] = _metrics(AD.run(guard=True, **kw))
                rows.append(row)
    key = "grid_os" if guard else "no_automation"
    sev = lambda r: (len(r[key]["blackout"]), r[key]["unserved_end_mw"], -r[key]["nadir_hz"])
    worst = sorted(rows, key=sev, reverse=True)
    singles = [r for r in rows if not r["unit"].endswith("ALL")]
    by_area = {a["name"]: max((r for r in singles if r["area"] == a["name"]), key=sev) for a in spec.areas}
    by_time = {t: max((r for r in singles if r["time_s"] == t), key=sev) for t in times}
    worse = [(r["unit"], r["time_s"], r["no_automation"]["unserved_end_mw"], r["grid_os"]["unserved_end_mw"]) for r in rows
             if guard and r["grid_os"]["unserved_end_mw"] > r["no_automation"]["unserved_end_mw"]]
    return {"n_cases": len(rows) * (2 if guard else 1), "rows": rows, "worst5": worst[:5], "worst_single_unit_by_area": by_area,
            "worst_single_unit_by_time": by_time, "baseline_case": next((r for r in rows if r["unit"].endswith("-u0") and r["time_s"] == 2.0 and r["area"] == spec.areas[1]["name"]), None),
            "grid_os_worse_than_none": worse, "grid_os_better_than_none": sum(1 for r in rows if guard and r["grid_os"]["unserved_end_mw"] < r["no_automation"]["unserved_end_mw"]),
            "unit_losses_causing_ufls": sum(1 for r in singles if r["no_automation"]["ufls_mw"] > 0), "n_single_unit_cases": len(singles)}


# ---- combined risk score (HYPOTHESIS) -----------------------------------------------------------------------------------
def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _fit(X: np.ndarray, y: np.ndarray, n_start: int = 12, seed: int = 0):
    """Logistic regression  y ~ sigmoid(X @ w + c)  fitted by least squares on the *score* (not on labels), multi-start."""
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    best = None
    for s in range(n_start):
        x0 = np.concatenate([rng.uniform(0, 30, d), [rng.uniform(-30, 0)]])
        r = least_squares(lambda p: _sig(X @ p[:d] + p[d]) - y, x0, bounds=([0] * d + [-300], [300] * d + [50]), max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def _predict(p, X):
    d = X.shape[1]
    return _sig(X @ p[:d] + p[d])


def combined_risk_score(n_perm: int = 300, seed: int = 1) -> dict:
    """HYPOTHESIS, not a finding. Model A: risk = sigmoid(a*util + c) (the existing calibration). Model B: risk = sigmoid(a*util + b*line + c)
    where `line` is the highest derated-limit loading of either line (dispatch proportional to derated capacity, as in adequacy_report).
    7 samples, 3 parameters: the in-sample fit is guaranteed to look good. The only evidence offered here is (i) leave-one-out error
    and (ii) a permutation test (shuffle the line-loading column; how often does a random column help as much?)."""
    spec, tl = load_area_spec(), load_area_timeline()
    rep = adequacy_report(spec, tl)
    util = np.array([sum(r["demand"]) / spec.derated_capacity_mw for r in tl])
    line = np.array([max(o["L1-2_pct"], o["L2-3_pct"]) / 100.0 for o in rep["rows"]])
    y = np.array([r["risk"] for r in tl])
    ts = [r["t"] for r in tl]
    XA, XB = util[:, None], np.stack([util, line], axis=1)
    pA, pB = _fit(XA, y), _fit(XB, y)
    predA, predB = _predict(pA, XA), _predict(pB, XB)

    def loo(X):
        e = []
        for i in range(len(y)):
            m = np.arange(len(y)) != i
            e.append(float(_predict(_fit(X[m], y[m], n_start=6), X[i:i + 1])[0] - y[i]))
        return np.array(e)
    eA, eB = loo(XA), loo(XB)
    i25 = ts.index(2.5)
    mae = lambda p: float(np.mean(np.abs(p - y)))
    # permutation test on the in-sample improvement of B over A
    gain = mae(predA) - mae(predB)
    rng = np.random.default_rng(seed)
    beats = 0
    for _ in range(n_perm):
        Xp = np.stack([util, rng.permutation(line)], axis=1)
        if mae(predA) - mae(_predict(_fit(Xp, y, n_start=4, seed=int(rng.integers(1e6))), Xp)) >= gain - 1e-12:
            beats += 1
    return {"hypothesis": True, "samples": len(y), "params": {"A": 2, "B": 3},
            "util": [round(float(x), 3) for x in util], "line_loading": [round(float(x), 3) for x in line], "reference_risk": y.tolist(),
            "A_util_only": {"w": [round(float(v), 2) for v in pA], "pred": [round(float(v), 3) for v in predA], "mae": round(mae(predA), 3),
                            "miss_at_2.5s": round(float(abs(predA[i25] - y[i25])), 3), "loo_mae": round(float(np.mean(np.abs(eA))), 3),
                            "loo_miss_at_2.5s": round(float(abs(eA[i25])), 3)},
            "B_util_plus_line": {"w": [round(float(v), 2) for v in pB], "pred": [round(float(v), 3) for v in predB], "mae": round(mae(predB), 3),
                                 "miss_at_2.5s": round(float(abs(predB[i25] - y[i25])), 3), "loo_mae": round(float(np.mean(np.abs(eB))), 3),
                                 "loo_miss_at_2.5s": round(float(abs(eB[i25])), 3)},
            "in_sample_gain_mae": round(gain, 4), "permutation_p": round((beats + 1) / (n_perm + 1), 3), "n_perm": n_perm,
            "reading": ("fixes the t=2.5 s miss in-sample" if abs(predB[i25] - y[i25]) < abs(predA[i25] - y[i25]) else "does not fix the t=2.5 s miss")
                       + "; leave-one-out and permutation p decide whether that is more than a 3-parameter fit to 7 points"}


def guard_policy_study(times=(0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)) -> dict:
    """GRID-OS guard v0.7 (whole blocks, N-1 re-secured after every loss, one block restored at a time) vs v0.8 (feeders, no N-1-1, dark areas excluded, batch
    restore) against doing nothing, over the same contingency set. Reports where each is worse than no automation (end-state and time-integrated unserved load)
    and what the saving costs in frequency quality."""
    out = {}
    for tag, ov in (("v07", {"guard_policy": "v07"}), ("v08", {})):
        r = contingency_sweep(times=times, ass_overrides=ov or None)
        rows = r["rows"]
        nonblack = [x for x in rows if not x["no_automation"]["blackout"]]
        single = [x for x in rows if not x["unit"].endswith("ALL")]
        out[tag] = {
            "cases": len(rows), "worse_than_none_end_state": sum(x["grid_os"]["unserved_end_mw"] > x["no_automation"]["unserved_end_mw"] for x in rows),
            "worse_than_none_energy": sum(x["grid_os"]["unserved_mws"] > x["no_automation"]["unserved_mws"] for x in rows),
            "better_than_none_end_state": sum(x["grid_os"]["unserved_end_mw"] < x["no_automation"]["unserved_end_mw"] for x in rows),
            "excess_unserved_mw_where_worse": int(sum(max(0, x["grid_os"]["unserved_end_mw"] - x["no_automation"]["unserved_end_mw"]) for x in rows)),
            "mean_shed_total_mw": round(float(np.mean([x["grid_os"]["shed_total_mw"] for x in rows])), 1),
            "mean_unserved_end_mw": round(float(np.mean([x["grid_os"]["unserved_end_mw"] for x in rows])), 1),
            "mean_unserved_mws": round(float(np.mean([x["grid_os"]["unserved_mws"] for x in rows]))),
            "ufls_cases": sum(x["grid_os"]["ufls_mw"] > 0 for x in rows),
            "min_nadir_single_unit_hz": min(x["grid_os"]["nadir_hz"] for x in single), "new_blackouts": sum(bool(x["grid_os"]["blackout"]) and not x["no_automation"]["blackout"] for x in rows),
            "critical_shed_cases": sum(x["grid_os"]["critical_shed_mw"] > x["no_automation"]["critical_shed_mw"] for x in rows),
            "mean_nadir_hz": round(float(np.mean([x["grid_os"]["nadir_hz"] for x in nonblack])), 3) if nonblack else None}
        if tag == "v07":
            out["none"] = {"mean_shed_total_mw": round(float(np.mean([x["no_automation"]["shed_total_mw"] for x in rows])), 1),
                           "mean_unserved_end_mw": round(float(np.mean([x["no_automation"]["unserved_end_mw"] for x in rows])), 1),
                           "mean_unserved_mws": round(float(np.mean([x["no_automation"]["unserved_mws"] for x in rows]))),
                           "ufls_cases": sum(x["no_automation"]["ufls_mw"] > 0 for x in rows),
                           "min_nadir_single_unit_hz": min(x["no_automation"]["nadir_hz"] for x in single),
                           "mean_nadir_hz": round(float(np.mean([x["no_automation"]["nadir_hz"] for x in nonblack])), 3) if nonblack else None}
    return out
