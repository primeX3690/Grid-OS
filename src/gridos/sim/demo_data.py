"""Data behind the 6 acts — computed once, consumed by both the API/dashboard and the video renderer."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from gridos.cosim.link import ReliableChannel, SimLink
from gridos.l4_ai.cascade_guard import classify_timeline
from gridos.l1_twin.gridspec import load_timeline
from . import scenarios as S
from .cascade_demo import compare_with_csv, run_cascade


def dec(a, n: int = 400) -> list:
    a = np.asarray(a, dtype=float)
    if len(a) > n:
        a = a[np.linspace(0, len(a) - 1, n).astype(int)]
    return [None if not np.isfinite(x) else round(float(x), 3) for x in a]


@lru_cache(maxsize=1)
def ops() -> dict:
    r = run_cascade("none", duration_s=1.7, t_fail=99.0)
    return {"t": dec(r["t"]), "names": r["names"], "line_ids": r["line_ids"],
            "loading": {k: dec(v) for k, v in r["line_loading"].items()},
            "freq": {n: dec(r[f"f:{n}"]) for n in r["names"]},
            "loads": {n: round(float(r[f"nominal:{n}"][-1]), 1) for n in r["names"]},
            "f_now": round(float(r[f"f:{r['names'][1]}"][-1]), 3),
            "max_loading": round(float(np.nanmax(r["max_loading"])), 1)}


@lru_cache(maxsize=1)
def cosim() -> dict:
    up = ReliableChannel(SimLink(loss=0.3, dup=0.2, reorder=0.2, corrupt=0.1, seed=3), SimLink(loss=0.3, seed=4), channel=0)
    lat = []
    for k in range(60):
        r = up.send(k, b"telemetry", 0.5 * k)
        lat.append(r.t_delivered - 0.5 * k)
    edge, central = run_cascade("edge"), run_cascade("central", comms={"up": {"outages": [(0, 100)]}})
    ns3 = None
    try:
        from gridos.cosim import ns3_link as N3
        if N3.available():
            N3.reset_world()
            ch = ReliableChannel(N3.Ns3Link(delay_ms=25, loss=0.3, run=3), N3.Ns3Link(delay_ms=25, loss=0.3, run=4))
            l3 = [ch.send(k, b"telemetry", 0.5 * k).t_delivered - 0.5 * k for k in range(40)]
            trips, ready = {}, {}
            for tag, loss in (("0%", 0.0), ("10%", 0.1), ("30%", 0.3), ("down", 1.0)):
                r_ = run_cascade("central", comms={"engine": "ns3", "delay_ms": 25, "loss": loss})
                trips[tag] = len(r_["trips"]); ready[tag] = None if r_["guard"].t_ready is None else round(r_["guard"].t_ready - r_["guard"].t_detect, 3)
            ns3 = {"stats": ch.stats, "latency_s": [round(x, 3) for x in l3], "central_trips": trips, "central_reaction_s": ready, "breaker_delay_s": 0.5,
                   "edge_trips_any_link": len(edge["trips"])}
    except Exception:
        ns3 = None
    return {"ns3": ns3, "stats": up.stats, "latency_s": [round(x, 3) for x in lat], "window_s": 0.5, "steps": 60,
            "comms_down": {"edge_trips": len(edge["trips"]), "edge_lost_mw": round(edge["lost_load_mw"], 1),
                           "central_trips": len(central["trips"]), "central_lost_mw": round(central["lost_load_mw"], 1)}}


def _cascade_pack(r: dict) -> dict:
    g = r["guard"]
    return {"t": dec(r["t"]), "loading": {k: dec(v) for k, v in r["line_loading"].items()}, "steps": r["steps"],
            "trips": [list(e) for e in r["trips"]], "lost_mw": round(r["lost_load_mw"], 1),
            "areas": r["areas"], "freq": {n: dec(r[f"f:{n}"]) for n in r["names"]},
            "shed_mw": 0.0 if g is None else round(g.shed_mw, 1),
            "margin_s": None if (g is None or g.t_act is None) else round(g.t_detect + 0.5 - g.t_act, 2)}


@lru_cache(maxsize=1)
def cascade() -> dict:
    r = run_cascade("none")
    out = _cascade_pack(r)
    t, L = r["t"], r["line_loading"]["L2-7"]
    over = next((float(t[i]) for i in range(len(t)) if np.isfinite(L[i]) and L[i] > 125.0), None)
    trip = r["trips"][0] if r["trips"] else None
    out["steps"] = [{"step": 1, "t": 1.8, "name": "LINE_A_FAILS", "detail": "L1-6 out of service"},
                    {"step": 2, "t": over, "name": "LINE_B_OVERLOADS", "detail": "L2-7 passes 125 % — breaker timer 0.5 s starts"},
                    {"step": 3, "t": None if trip is None else trip[0], "name": "LINE_B_TRIPS",
                     "detail": "no automation: breaker opens, north zone separated and blacks out"}]
    return out


@lru_cache(maxsize=1)
def guard() -> dict:
    return {"edge": _cascade_pack(run_cascade("edge")), "hvdc": _cascade_pack(run_cascade("edge", hvdc=True))}


@lru_cache(maxsize=1)
def voltage_hvdc() -> dict:
    off, on = S.voltage_demo(False), S.voltage_demo(True)
    oel = S.voltage_demo(True, oel={"ceiling": 1.5, "k": 12.5})
    return {"t": dec(on["t"]), "vmin_off": dec(off["min_vm"]), "vmin_on": dec(on["min_vm"]), "vmin_oel": dec(oel["min_vm"]),
            "oel_active_t": [e[0] for e in oel["events"] if e[1] == "OEL_ACTIVE"][:8],
            "tap_moves": on["vc"].tap_moves, "shunt_switchings": sum(len(s.switchings) for s in on["vc"].shunts),
            "avr_limit_events": sum(e[1] == "AVR_LIMIT" for e in on["events"]),
            "worst_off": round(float(np.nanmin(off["min_vm"])), 3), "worst_on": round(float(np.nanmin(on["min_vm"])), 3),
            "v_oel_early": round(float(oel["min_vm"][5]), 3), "v_base_early": round(float(on["min_vm"][5]), 3),
            "v_oel_after": round(float(oel["min_vm"][15]), 3)}


@lru_cache(maxsize=1)
def hvdc() -> dict:
    c = S.hvdc_dc_transients()
    runs = {"const": S.hvdc_support("CONST_P"), "support": S.hvdc_support("FREQ_SUPPORT"), "epc": S.hvdc_support("CONST_P", emergency=True),
            "dyn": S.hvdc_support("FREQ_SUPPORT", dynamic=True), "fault": S.hvdc_support("FREQ_SUPPORT", dynamic=True, dc_fault=(5.6, 5.65))}
    return {"cases": {k: {"t": dec(v["t"], 300), "p_b": dec(v["p_b"], 300), "v_b": dec(v["v_b"], 300), "log": [list(e) for e in v["log"]]} for k, v in c.items()},
            "t": dec(runs["const"]["t"], 240), "fB": {k: dec(v["fB"], 240) for k, v in runs.items()},
            "nadir_hz": {k: round(v["nadir_B_hz"], 3) for k, v in runs.items()},
            "p_during_fault_mw": runs["fault"]["p_during_fault_mw"]}


@lru_cache(maxsize=1)
def protection() -> dict:
    a, b = S.generator_protection_demo(True), S.generator_protection_demo(False)
    pack = lambda r: {"f": dec(np.where(r["f"] > 0, r["f"], np.nan), 300), "blackout": r["blackout"], "gen_trips": [list(x) for x in r["gen_trips"]],
                      "shed_mw": round(r["shed_mw"], 1), "nadir_hz": round(r["nadir_hz"], 2)}
    return {"t": dec(a["t"], 300), "with_ufls": pack(a), "without_ufls": pack(b)}


@lru_cache(maxsize=1)
def adequacy() -> dict:
    from gridos.l1_twin.gridspec_v2 import adequacy_report
    from . import adequacy_demo as AD
    rep = adequacy_report()
    n, g = AD.run(), AD.run(guard=True)
    return {"derating": rep["derating"], "largest_unit_mw": rep["largest_unit_derated_mw"], "max_line_pct": rep["max_line_pct"],
            "insecure_at": rep["insecure_at"], "rows": [{k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
                                                         for k, v in r.items()} for r in rep["rows"]],
            "risk_model": {k: rep["risk_model"][k] for k in ("k", "u0", "mae", "corr", "pred", "worst_miss")},
            "t": dec(n["t"], 240), "f_none": dec(n["f2"], 240), "f_gos": dec(g["f2"], 240),
            "none": {"nadir_hz": round(n["nadir_hz"], 2), "ufls_mw": round(n["ufls_shed_mw"]), "ufls_stages": n["ufls_stages"]},
            "grid_os": {"nadir_hz": round(g["nadir_hz"], 2), "guard_mw": round(g["guard_shed_mw"]), "ufls_mw": round(g["ufls_shed_mw"]),
                        "first_action_s": g["guard"].steps[0][0], "critical_shed_mw": g["critical_shed_mw"]},
            "reference_shed_mw": 360, "sensitivity": AD.sensitivity()}


@lru_cache(maxsize=1)
def replay() -> dict:
    r = run_cascade("edge")
    ref = load_timeline()
    cmp = compare_with_csv(r)
    rows = [{"t": x["t"], "loads": [round(v, 1) for v in x["loads"]], "f": round(x["f"], 3), "status": s}
            for x, s in zip(r["timeline_rows"], r["statuses"])]
    return {"reference": [{"t": x["t"], "loads": x["loads"], "f": x["f"], "status": x["status"]} for x in ref],
            "simulated": rows[:14], "same_sequence": cmp["same_sequence"], "sequence": cmp["mine"],
            "classifier_matches_csv": classify_timeline(ref) == [x["status"] for x in ref]}
