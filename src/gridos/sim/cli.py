"""`gridos` command line: run scenarios, forecasts, render investor video, serve API."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _summary(name: str) -> dict:
    from . import scenarios as S
    if name == "synthetic-inertia":
        off, on = S.synthetic_inertia(False), S.synthetic_inertia(True)
        return {"lost_mw": off["lost_mw"],
                "without_SI": {"nadir_hz": round(off["nadir_hz"], 3), "max_rocof_hz_s": round(off["max_rocof"], 2),
                               "ufls_events": len(off["ufls_events"])},
                "with_SI": {"nadir_hz": round(on["nadir_hz"], 3), "max_rocof_hz_s": round(on["max_rocof"], 2),
                            "ufls_events": len(on["ufls_events"])}}
    if name == "black-start":
        r = S.black_start()["report"]
        return {"completed": r.completed, "duration_s": round(r.duration_s), "restored": r.restored_fraction,
                "f_min": round(r.f_min, 3), "f_max": round(r.f_max, 3), "events": len(r.events)}
    if name == "cyber-attack":
        r = S.cyber_attack()
        return {k: r[k] for k in ("liar", "forger", "killed", "detected_at_s", "wrongly_quarantined",
                                  "connectivity", "ledger_size", "ledger_acyclic", "stats")}
    if name == "cross-border":
        r = S.cross_border()
        res = r["result"]
        return {"sent_mw": round(res.sent_mw), "delivered_mw": round(res.delivered_mw), "loss_mw": round(res.loss_mw),
                "unmet": {k: round(v) for k, v in res.unmet.items()},
                "net_import_mw": {n: round(a.tie_import_mw) for n, a in r["twin"].areas.items()},
                "avoided_tCO2": round(r["carbon"].total_avoided_t, 1), "carbon_chain_ok": r["carbon"].verify_chain(),
                "routes": [{"path": "->".join(a.path), "sent": round(a.sent_mw), "delivered": round(a.delivered_mw)}
                           for a in res.allocations]}
    if name == "network-down":
        r = S.network_down()
        return {"blackout_avoided": r["blackout_avoided"], "nadir_hz": round(r["nadir_hz"], 3),
                "f_final_hz": round(r["f_final_hz"], 3), "mesh_connectivity": r["mesh_connectivity_during_outage"],
                "autonomous_events": len(r["autonomous_events"]), "local_shed_actions": len(r["ufls_events"])}
    if name == "mesh-partition":
        return S.mesh_partition_recovery()
    if name == "sandbox":
        from gridos.l5_intel.sandbox import compare_codes
        return {r["code"]: {k: r[k] for k in ("nadir_hz", "max_dev_hz", "pct_in_band", "compliant")} for r in compare_codes()}
    if name == "powerflow":
        from gridos.l1_twin.powerflow import Network, ac_power_flow, loadability_margin, n_minus_1, summarize
        out = {}
        for c in ("ieee14", "ieee30", "ieee118", "ieee300"):
            net = Network.from_json(c).with_derived_ratings(1.25); r = ac_power_flow(net); n1 = n_minus_1(net, r)
            out[c] = {**summarize(net, r), "n_minus_1": {k: sum(x["status"] == k for x in n1) for k in ("secure", "violation", "islanding", "diverged")},
                      "margin": loadability_margin(net)}
        return out
    if name == "multi-area":
        r = S.multi_area()
        i, j = r["interconnected"], r["fixed_schedule"]
        return {"nadir_hz": {"interconnected": [round(float(i["f:Z1"].min()), 3), round(float(i["f:Z0"].min()), 3)],
                             "fixed_schedule_Z1": round(float(j["f:Z1"].min()), 3)},
                "final_hz": round(float(i["f:Z1"][-1]), 3), "tie_flow_mw": {"before": round(float(i["tie_flow"][2]), 1), "after_agc": round(float(i["tie_flow"][-1]), 1)}}
    if name == "coupled":
        out = {}
        for tag, (m, s_) in {"secure": (1.5, 0.5), "stressed": (1.08, 1.5)}.items():
            r = S.coupled_contingency(m, s_)
            out[tag] = {"min_vm": round(float(np.nanmin(r["min_vm"])), 3), "max_loading_pct": round(float(np.nanmax(r["max_loading"])), 0),
                        "trips": sum(e[1] == "TRIP" for e in r["events"]), "lost_load_mw": round(float(r["lost_load_mw"]), 1),
                        "energized": r["energized"], "events": r["events"][:4]}
        return out
    if name == "comms":
        from .comms import aggregate_under_loss, lossy_poll
        return {"poll": lossy_poll(3000, 0.1, 0.05), "aggregate": aggregate_under_loss(500_000, 500)}
    if name == "cascade":
        from .cascade_demo import compare_with_csv, run_cascade
        out = {}
        for tag, kw in {"no_automation": {"guard": "none"}, "edge_automation": {"guard": "edge"}, "edge_plus_hvdc": {"guard": "edge", "hvdc": True},
                        "central_comms_down": {"guard": "central", "comms": {"up": {"outages": [(0, 100)]}}}}.items():
            r = run_cascade(**kw); g = r["guard"]
            out[tag] = {"steps": [f"{s_['step']}:{s_['name']}@{s_['t']}" for s_ in r["steps"]], "trips": len(r["trips"]),
                        "lost_load_mw": round(r["lost_load_mw"], 1), "shed_mw": 0 if g is None else round(g.shed_mw, 1),
                        "csv_status_sequence_match": compare_with_csv(r)["same_sequence"]}
        return out
    if name == "adequacy":
        from . import adequacy_demo as AD
        from gridos.l1_twin.gridspec_v2 import adequacy_report
        rep = adequacy_report(); n, g = AD.run(), AD.run(guard=True)
        return {"derating": rep["derating"], "max_line_pct": rep["max_line_pct"], "n_minus_1_insecure_at_s": rep["insecure_at"],
                "risk_model": {k: rep["risk_model"][k] for k in ("k", "u0", "mae", "corr", "worst_miss")},
                "no_automation": {"nadir_hz": round(n["nadir_hz"], 2), "ufls_mw": round(n["ufls_shed_mw"])},
                "grid_os": {"nadir_hz": round(g["nadir_hz"], 2), "guard_mw": round(g["guard_shed_mw"]), "ufls_mw": round(g["ufls_shed_mw"]), "first_action_s": g["guard"].steps[0][0]},
                "reference_shed_mw": 360, "sensitivity": AD.sensitivity()}
    if name == "hvdc-dc":
        c = S.hvdc_dc_transients()
        return {k: {"p_b_range_mw": [round(float(v["p_b"].min()), 1), round(float(v["p_b"].max()), 1)], "vdc_max_pu": round(float(v["v_a"].max()), 3),
                    "events": [e[1] for e in v["log"]]} for k, v in c.items()}
    if name == "cascade-sweep":
        from .cascade_demo import cascade_sensitivity
        return cascade_sensitivity()
    if name == "cosim":
        from .demo_data import cosim
        d = cosim()
        return {"steps": d["steps"], **d["stats"], "max_latency_s": max(d["latency_s"]), "window_s": d["window_s"], "comms_down": d["comms_down"]}
    if name == "voltage":
        S_ = S.voltage_demo
        off, on = S_(False), S_(True)
        return {"worst_min_vm": {"no_control": round(float(np.nanmin(off["min_vm"])), 3), "with_control": round(float(np.nanmin(on["min_vm"])), 3)},
                "tap_moves": on["vc"].tap_moves, "shunt_switchings": sum(len(x.switchings) for x in on["vc"].shunts),
                "avr_limit_events": sum(e[1] == "AVR_LIMIT" for e in on["events"])}
    if name == "protection":
        a, b = S.generator_protection_demo(True), S.generator_protection_demo(False)
        return {"with_ufls": {"blackout": a["blackout"], "gen_trips": len(a["gen_trips"]), "shed_mw": a["shed_mw"], "nadir_hz": round(a["nadir_hz"], 2)},
                "without_ufls": {"blackout": b["blackout"], "gen_trips": len(b["gen_trips"]), "nadir_hz": round(b["nadir_hz"], 2)}}
    if name == "hvdc":
        return {m: {k: round(v, 3) if isinstance(v, float) else v for k, v in S.hvdc_support(m, emergency=e).items() if k in ("nadir_B_hz", "nadir_A_pu", "p_max_mw")}
                for m, e in (("CONST_P", False), ("FREQ_SUPPORT", False), ("EPC", True))}
    if name == "scale":
        from .scale import scaling_table
        return scaling_table()
    if name in V14:
        from .round13_demos import summary as _r13
        return _r13(name)
    if name in V07:
        return _summary_v07(name)
    if name in V08:
        return _summary_v08(name)
    if name in V09:
        from .spec_demos import summary
        return summary(name)
    if name in V10:
        from .domain_demos import summary as _dsum
        return _dsum(name)
    if name in V11:
        from .field_demos import summary as _fsum
        return _fsum(name)
    if name in V12:
        from .central_demos import summary as _csum
        return _csum(name)
    if name in V13:
        from .regional_demos import summary as _rsum
        return _rsum(name)
    raise SystemExit(f"unknown scenario {name}")


from .spec_demos import V09   # noqa: E402  (design-note implementation scenarios, docs/SPEC_TRACE.md)
from .regional_demos import V13   # noqa: E402  (tenth round: regional plug-ins, docs/REGIONAL.md)
from .central_demos import V12   # noqa: E402  (seventh round: central core, data-centre, microgrid/resync/P2P/FDI, live replay; docs/CENTRAL_AND_VIDEO.md)
from .field_demos import V11   # noqa: E402  (sixth round: layer bus, DID/ZKP, theft/loss, generation stages, EV, DER; docs/FIELD_AND_GENERATION.md)
from .domain_demos import V10   # noqa: E402  (data-centre / data plane / DNP3 / zero trust / HA / prediction scenarios, docs/DOMAINS.md)

V07 = ["area-sweeps", "contingency-sweep", "risk-score", "mtdc", "machine", "cascade-full", "market", "sparse-powerflow", "comms-corr", "scale-mp", "zones", "exchange", "blackstart-check", "latency"]


V08 = ["ne39", "mtdc-dyn", "machine-v08", "uc", "loop-angles", "blackstart-handover-first", "guard-policy", "relay", "real-data", "risk-validation", "article6", "hil-map", "audit",
       "n2-ac", "uc118", "earth-fault", "ne39-cascade", "entsoe-ref", "double-peak",
       "earth-fault-mutual", "n2-voltage-followup"]


def _summary_v08(name: str) -> dict:
    """v0.8 scenarios (`run v0.8` runs them in one go; guard-policy and risk-validation take a few minutes)."""
    import numpy as np
    if name == "ne39":
        from gridos.l1_twin import ne39
        n = ne39.load()
        n1, n2 = ne39.n1_ac(n), ne39.n2_dc(n)
        return {"case": {"buses": 39, "lines": 34, "transformers": 12, "units": 10, "capacity_mw": 6200, "peak_mw": 5900},
                "n1_ac": {k: n1[k] for k in ("cases", "base_max_loading_pct", "worst_loading_pct_of_rate_a")} | {"violations": len(n1["violations"]), "islanding_branches": len(n1["islanding"])},
                "n2_dc": n2, "largest_unit_loss": ne39.largest_unit_loss(n),
                "frequency_sweep_headroom_10pct": {k: v["nadir_hz"] for k, v in ne39.frequency_sweep(headroom_frac=0.10).items()},
                "restoration_min_vs_coal_ramp_pct_per_min": {c: ne39.restoration_after_unit_loss(c, headroom_frac=0.25)["minutes"] for c in (0.5, 1.0, 2.0, 3.0)}}
    if name == "mtdc-dyn":
        from .mtdc_dyn_demo import dc_cases
        return dc_cases()
    if name == "machine-v08":
        from .machine_demo import governor_damping_sweep, saturation_case
        return {"saturation": saturation_case(), "governor_damping": governor_damping_sweep()}
    if name == "uc":
        from gridos.l1_twin.powerflow import Network
        from gridos.l3_packets import uc
        net = Network.from_json("ieee30").with_derived_ratings(1.3, floor_mva=15.0)
        t = np.arange(24)
        scale = 0.50 + 0.50 / (1 + np.exp(-(t - 14) / 0.5))
        kinds = [None] * 6
        for r_, g in enumerate(np.argsort(uc.default_costs(net))):
            kinds[g] = ["coal", "coal", "coal", "coal", "coal", "gas"][r_]
        units = uc.unit_types(net, dt_h=0.25, kinds=kinds)
        for u in units:
            u.ramp_up *= 0.25; u.ramp_down *= 0.25
        uc.initial_state(net, units, scale[0])
        r = uc.commit(net, scale, units, dt_h=0.25, time_limit_s=30)
        free = uc.commit(net, scale, units, dt_h=0.25, ramping=False, time_limit_s=30, price=False)
        return {"cost": round(r.cost, 1), "cost_without_ramp_limits": round(free.cost, 1), "ramp_violations_uc": uc.ramp_violations(r.p, units), "ramp_violations_static_dispatch": uc.ramp_violations(uc.static_dispatch_series(net, scale, units), units),
                "ramp_violations_uc_without_ramp_rows": uc.ramp_violations(free.p, units), "mean_lmp": [round(float(x), 1) for x in r.lmp.mean(axis=1)[::3]], "uplift": round(r.uplift["total"]), "binding_ramp_rows": r.info["ramp_binding_rows"]}
    if name == "loop-angles":
        from gridos.l1_twin.powerflow import Network
        from gridos.l1_twin.zonegraph import build_multizone
        net = Network.from_json("ieee118").with_derived_ratings(1.6)
        a, b = build_multizone(net, 4, meshed_angles=False)[0].msys.loop_report(), build_multizone(net, 4, meshed_angles=True)[0].msys.loop_report()
        return {"legacy": a, "zone_angles": b}
    if name == "blackstart-handover-first":
        from dataclasses import replace
        from gridos.l4_ai.black_start_fsm import Params, model_check
        p = Params(sync_mw=(60.0,), ren_mw=(), load_mw=(30.0, 22.0), gfm_pmax=40.0, base_sync_mw=0.0)
        out = {}
        for hf in (False, True):
            r = model_check(replace(p, handover_first=hf))
            out["handover_first" if hf else "v0.7_policy"] = {"safe": r.safe, "complete_reachable": r.complete_reachable, "stuck_states": len(r.stuck), "stalled_states": len(r.stalled)}
        return out
    if name == "guard-policy":
        from .area_sweeps import guard_policy_study
        return guard_policy_study()
    if name == "relay":
        from gridos.l1_twin import distance_relay as D, ne39
        n = ne39.load()
        mho, quad = D.line_study(n), D.line_study(n, D.RelaySettings(characteristic="quad"), rf_frac=0.3)
        return {"zone1_fast_share": mho["mean_fast_share"], "end_zone_300ms_share": mho["mean_slow_share"], "pott_worst_clear_s": max(x["worst_clear_s"] for x in D.line_study(n, D.RelaySettings(pott=True))["rows"]),
                "mho_unseen_at_rf_0.3": round(float(np.mean([x["unseen"] for x in D.line_study(n, rf_frac=0.3)["rows"]])), 3), "quad_unseen_at_rf_0.3": round(float(np.mean([x["unseen"] for x in quad["rows"]])), 3),
                "zone2_conflicts": len(D.zone2_coordination(n)["conflicts"]), "recommended_t2_s": D.zone2_coordination(n)["recommended_t2_s"], "load_encroachment": D.load_encroachment(n)["count"]}
    if name == "real-data":
        from gridos.l5_intel import real_data as R
        return {"facts": len(R.FACTS), "by_kind": {k: sum(f.kind == k for f in R.FACTS) for k in ("published", "derived", "synthetic")}, "profiles": {r: R.profile_summary(r) for r in ("india", "nepal", "entsoe", "gcc")}}
    if name == "risk-validation":
        from .long_timeline import validate_risk_model
        return validate_risk_model()
    if name == "article6":
        from gridos.l3_packets.article6 import Authorization, ITMOLedger
        L = ITMOLedger()
        L.authorize(Authorization("NP-HYDRO-001", "NP", 2026, 2028, 1e6, acquirers=("IN",)))
        for i in range(3):
            L.receipt(f"p{i}", "NP", "IN", 5000.0, f"interval-{i}", "NP-HYDRO-001")
        b = L.issue("NP-HYDRO-001", ["p0", "p1", "p2"], 2026)
        f = L.first_transfer(b, "IN", 6000, year=2026)
        L.use_ndc(f, 2030)
        return {"balance": L.ca_balance_check(), "NP_emissions_adjustment": L.emissions_balance("NP"), "IN_emissions_adjustment": L.emissions_balance("IN"), "btr_rows": L.btr_structured_summary(2026)}
    if name == "hil-map":
        from gridos.l1_twin.hil_channelmap import DacDriver
        return {"16_bit": DacDriver(bits=16).table()[:4] + ["..."], "lsb_ia_12bit_A": DacDriver(bits=12).lsb_eng("Ia"), "lsb_ia_16bit_A": DacDriver(bits=16).lsb_eng("Ia")}
    if name == "n2-ac":
        from gridos.l1_twin import ne39
        r = ne39.n2_ac()
        return {k: v for k, v in r.items() if k != "worst"} | {"worst_cases": [(w["pair"], round(w["loading_a"], 1)) for w in r["worst"]]}
    if name == "uc118":
        from gridos.l1_twin.powerflow import Network
        from gridos.l3_packets import uc
        net = Network.from_json("ieee118").with_derived_ratings(1.4, floor_mva=60.0)
        t = np.arange(16)
        scale = 0.7 + 0.3 / (1 + np.exp(-(t - 8) / 1.2))
        units = uc.unit_types(net, dt_h=0.25)
        uc.initial_state(net, units, scale[0])
        r = uc.commit_rolling(net, scale, units, window=8, advance=4, dt_h=0.25, time_limit_s=30, mip_gap=1e-2, warm_lp=True)
        return {"units": len(units), "periods": 16, "windows": r.info["windows"], "cost": round(r.cost, 1), "ramp_violations": uc.ramp_violations(r.p, units), "shed_mw": float(r.shed.sum()),
                "max_balance_error_mw": float(np.abs(r.p.sum(axis=1) + r.shed.sum(axis=1) - r.demand).max())}
    if name == "earth-fault":
        from gridos.l1_twin import distance_relay as D, earth_fault as E, ne39
        n = ne39.load()
        pick = lambda r: {k: r[k] for k in ("mean_fast_share", "mean_slow_share", "mean_unseen", "mean_reach_error_pct")}
        return {"compensated_mho": pick(E.ground_line_study(n)), "uncompensated_mho": pick(E.ground_line_study(n, compensate=False)), "mho_rf_0.3": pick(E.ground_line_study(n, rf_frac=0.3)),
                "quad_rf_0.3": pick(E.ground_line_study(n, D.RelaySettings(characteristic="quad"), rf_frac=0.3))}
    if name == "earth-fault-mutual":
        from gridos.l1_twin import earth_fault as E, ne39
        n, kinds = ne39.load(), ne39.branch_kinds()
        k = [i for i in range(46) if kinds[i] == "line"][3]
        n2, k2, new = E.add_parallel_circuit(n, k, kinds)
        return {"double_circuit_of_line": k, "z0m_over_z1_1.5": E.mutual_coupling_study(n2, k, k2, 1.5), "z0m_over_z1_1.5_rf_0.3": E.mutual_coupling_study(n2, k, k2, 1.5, rf_frac=0.3)}
    if name == "n2-voltage-followup":
        from .ne39_cascade import n2_voltage_followup
        r = n2_voltage_followup()
        return {"base_margin": r["base_margin"], "collapse_cases": r["collapse_cases"], "stable_cases": r["stable_cases"],
                "pairs": [{"pair": x["pair"], "lines": x["lines"], "snapshot": x["snapshot"], "margin": x["margin"], "lost_mw": x["cascade"]["lost_mw"], "first_cascade_k": x["first_cascade_k"],
                           "chain": x["cascade"]["chain"]} for x in r["pairs"]]}
    if name == "ne39-cascade":
        from .ne39_cascade import study
        keep = ("cases", "cascading_without_guard", "cascading_with_guard", "mean_lost_mw", "guard_mean_lost_mw", "worst_lost_mw", "guard_better", "guard_worse")
        return {tag: {k: v for k, v in study(c, **kw).items() if k in keep} for tag, (c, kw) in {"sized": ("sized", {}), "derived": ("derived", {}), "derated_75": ("derated", {"derate": 0.75}),
                                                                                                "derated_60": ("derated", {"derate": 0.60})}.items()}
    if name == "entsoe-ref":
        from gridos.l1_twin.freq_aggregate import entsoe_reference_incident
        return {f"H={h:g}s": entsoe_reference_incident(h) for h in (3.0, 5.0, 8.0)}
    if name == "double-peak":
        from gridos.l5_intel.real_data import anchor_report, double_peak_day
        h, y = double_peak_day(15)
        return {"anchor_report": anchor_report(h, y), "pu_by_hour": {int(x): round(float(v), 3) for x, v in zip(h, y) if x == int(x)}}
    if name == "audit":
        import subprocess
        import pathlib
        p = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve().parents[3] / "tools" / "audit.py"), "--python"], capture_output=True, text=True)
        return {"returncode": p.returncode, "output": (p.stdout + p.stderr).strip().splitlines()[-3:]}
    raise SystemExit(f"unknown scenario {name}")


def _summary_v07(name: str) -> dict:
    """v0.7 scenarios (not part of `run all`; `run v0.7` runs them in one go)."""
    if name == "area-sweeps":
        from .area_sweeps import parameter_sweep
        r = parameter_sweep()
        row = lambda x: {"value": x["value"], "none_shed_mw": x["no_automation"]["shed_total_mw"], "none_nadir_hz": x["no_automation"]["nadir_hz"], "grid_os_shed_mw": x["grid_os"]["shed_total_mw"], "grid_os_nadir_hz": x["grid_os"]["nadir_hz"], "max_line_pct": x["no_automation"]["max_line_pct"]}
        return {k: [row(x) for x in r[k]] for k in ("ramp_mw_s", "unit_size_mw", "line_x_pu")} | {"grid_os_costs_more_unserved_at": {k: r[f"{k}_grid_os_worse_at"] for k in ("ramp_mw_s", "unit_size_mw", "line_x_pu")}}
    if name == "contingency-sweep":
        from .area_sweeps import contingency_sweep
        r = contingency_sweep()
        return {"cases": r["n_cases"], "worst5": [{k: x[k] for k in ("unit", "time_s")} | {"unserved_mw_no_automation": x["no_automation"]["unserved_end_mw"], "unserved_mw_grid_os": x["grid_os"]["unserved_end_mw"]} for x in r["worst5"]],
                "grid_os_better_in": r["grid_os_better_than_none"], "grid_os_worse_in": len(r["grid_os_worse_than_none"]), "single_unit_cases_with_ufls_without_automation": f"{r['unit_losses_causing_ufls']}/{r['n_single_unit_cases']}"}
    if name == "risk-score":
        from .area_sweeps import combined_risk_score
        return combined_risk_score(n_perm=200)
    if name == "mtdc":
        from gridos.l1_twin.hvdc_multi import DCCable, DCTerminal, MTDCNetwork
        T = {"A": DCTerminal("A", "A", rating_mw=500, mode="DROOP", droop_mw_per_pu=1000, p_order_mw=250), "B": DCTerminal("B", "B", rating_mw=500, mode="DROOP", droop_mw_per_pu=3000, p_order_mw=250),
             "C": DCTerminal("C", "C", rating_mw=500, mode="P", p_order_mw=-500)}
        n = MTDCNetwork(T, [DCCable("A", "B", 0.01), DCCable("B", "C", 0.01), DCCable("A", "C", 0.012)])
        n.solve({"A": 250, "B": 250, "C": -500}); a = {k: round(t.p_dc_mw, 1) for k, t in T.items()}
        n.solve({"A": 250, "B": 250, "C": -300}); b = {k: round(t.p_dc_mw, 1) for k, t in T.items()}
        return {"before": a, "sink_loses_200MW_droop_sharing": b, "dc_voltage_pu": {k: round(v, 4) for k, v in n.v.items()}, "cable_loss_mw": round(n.cable_loss_mw, 2)}
    if name == "machine":
        from . import machine_demo as M
        return {"pss": M.pss_damping(), "uel": [M.uel_case(False), M.uel_case(True)], "loss_of_sync": M.los_scan()}
    if name == "cascade-full":
        from .cascade_study import study
        s_ = study("ieee118", 1.3, 1.0, n_lines=30, n_gens=6)
        return {k: s_[k] for k in ("cases", "cascading", "mean_lost_mw", "guard_mean_lost_mw", "guard_better", "guard_worse", "worst")}
    if name == "market":
        import numpy as np
        from gridos.l1_twin.powerflow import Network
        from gridos.l3_packets import market as M
        net = Network.from_json("ieee118").with_derived_ratings(2.5, floor_mva=50.0)      # derived ratings need N-1 headroom, else the secure clearing must shed load (see docs/V07.md)
        r0, r1 = M.clear(net), M.clear(net, n1=True)
        st = M.settle(net, r1)
        return {"cost_usd_h": {"N-0": round(r0.cost), "N-1_secure": round(r1.cost)}, "lmp_spread_usd_mwh": {"N-0": round(float(np.ptp(r0.lmp)), 2), "N-1_secure": round(float(np.ptp(r1.lmp)), 2)},
                "congested_lines": {"N-0": len(r0.congested), "N-1_secure": len(r1.congested)}, "load_shed_mw_N-1": round(float(r1.shed.sum()), 1), "n1_constraints_added": r1.contingency_rows, "binding_contingencies": len(r1.binding_contingencies), "settlement": {k: round(v, 2) if isinstance(v, float) else v for k, v in st.items()}}
    if name == "sparse-powerflow":
        import time
        from gridos.l1_twin.powerflow import Network, ac_power_flow
        out = {}
        for c in ("ieee300", "pegase1354", "pegase2869", "pegase9241"):
            net = Network.from_json(c); t = time.perf_counter(); r = ac_power_flow(net); out[c] = {"buses": net.n, "iterations": r.iterations, "seconds": round(time.perf_counter() - t, 3), "loss_mw": round(r.loss_mw, 1)}
        return out
    if name == "comms-corr":
        from .comms_corr import estimator_study, reassociation_storm
        st = estimator_study(trials=40)
        pick = lambda rows: {x["loss"]: {k: v["bias_pct"] for k, v in x.items() if isinstance(v, dict)} for x in rows}
        return {"bias_pct_independent": pick(st["independent"]), "bias_pct_correlated": pick(st["correlated"]), "storm_lls": reassociation_storm(hls=False), "storm_hls5": reassociation_storm(hls=True), "no_storm_short_outage": reassociation_storm(dark_s=60)}
    if name == "scale-mp":
        from .scale_mp import benchmark
        return benchmark(1_000_000, 1000, (1, 2, 4), steps=3)
    if name == "zones":
        from .zone_study import multizone_trip
        r = multizone_trip(couple_every_s=0.1, duration_s=20.0)
        return {k: r[k] for k in ("zones", "edges", "is_tree", "couple_every_s", "lost_mw", "nadir_hz", "final_hz", "initial_tie_vs_network_mw", "max_tie_vs_network_mw")}
    if name == "exchange":
        from .zone_study import exchange_study
        return {f"step_{st_}s": [{k: v for k, v in x.items() if k in ("loss", "p50_ms", "p99_ms", "deadline_miss_frac", "exactly_once_in_order")} for x in exchange_study(st_)] for st_ in (0.5, 0.1, 0.05)} | {"windowed_arq_step_0.05s": [{k: v for k, v in x.items() if k in ("loss", "p50_ms", "p99_ms", "deadline_miss_frac", "frames_per_step", "gaps", "exactly_once_in_order")} for x in __import__("gridos.sim.zone_study", fromlist=["x"]).exchange_study_windowed(0.05)]}
    if name == "blackstart-check":
        from gridos.l4_ai.black_start_fsm import Params, model_check
        from dataclasses import replace
        p = Params.from_area(S_build_demo())
        a, b = model_check(p), model_check(replace(p, freeze_pickup_in_handover=False))
        return {"v0.7_guards": {"states": a.states, "safe": a.safe, "stalled": len(a.stalled), "stuck": len(a.stuck), "complete_reachable": a.complete_reachable, "shortest_trace_len": len(a.shortest_to_complete)},
                "v0.6_guards": {"safe": b.safe, "first_violation": b.violations[0][0] if b.violations else None, "counterexample": b.violations[0][1] if b.violations else None}}
    if name == "latency":
        from .latency_budget import run_all
        return run_all(500)
    raise SystemExit(f"unknown scenario {name}")


def S_build_demo():
    from .scenarios import build_demo_area
    return build_demo_area()


V14 = ["safe-mode", "multi-tariff", "prepaid-meter", "mc-1000"]          # thirteenth round: wrong data / cut link / spoofing -> safe mode (docs/ROBUSTNESS.md)

SCENARIOS = ["synthetic-inertia", "black-start", "cyber-attack", "cross-border", "network-down",
             "mesh-partition", "sandbox", "powerflow", "multi-area", "coupled", "comms", "cascade", "cascade-sweep", "adequacy", "cosim", "voltage", "hvdc", "hvdc-dc", "protection", "scale"]


def main(argv=None) -> int:
    import sys as _sys
    _argv = _sys.argv[1:] if argv is None else list(argv)
    if _argv and _argv[0] == "license":                     # delegated before parsing: these have their own options (argparse REMAINDER cannot pass leading --flags)
        from gridos.licensing.cli import main as _lic_main
        return _lic_main(_argv[1:])
    if _argv and _argv[0] == "onboard":
        from gridos.onboard.cli import main as _onb_main
        return _onb_main(_argv[1:])
    p = argparse.ArgumentParser("gridos", description="GRID-OS National Energy Operating System")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a scenario"); r.add_argument("scenario", choices=SCENARIOS + V07 + V08 + V09 + V10 + V11 + V12 + V13 + V14 + ["all", "v0.7", "v0.8", "spec", "domains", "field", "central", "regional"])
    f = sub.add_parser("forecast", help="demand forecast benchmark on synthetic regional data")
    f.add_argument("--region", default="all")
    f.add_argument("--models", default="naive,hgb,xgboost,prophet")
    v = sub.add_parser("render", help="render investor demo video (mp4)")
    v.add_argument("--out", default="outputs/gridos_demo.mp4"); v.add_argument("--seconds", type=int, default=120)
    v.add_argument("--fps", type=int, default=10)
    v2 = sub.add_parser("video-v2", help="render the second demo video (acts_v2: RE + forecast, microgrid islanding, resync, P2P, cyber)"); v2.add_argument("--out", default="demo_v2.mp4"); v2.add_argument("--seconds", type=int, default=96); v2.add_argument("--fps", type=int, default=8)
    sub.add_parser("acts", help="print the 6-act video/dashboard script")
    sub.add_parser("v4-demo", help="run the V4 reference architecture end to end (all five layers) and print the result")
    s = sub.add_parser("serve", help="start REST API"); s.add_argument("--port", type=int, default=8080)
    u = sub.add_parser("user-add", help="create or replace a dashboard v2 user (password read from GRIDOS_NEW_PASSWORD or prompted)")
    u.add_argument("name"); u.add_argument("role", choices=["viewer", "operator", "admin"]); u.add_argument("--users", default=None, help="user file (default: $GRIDOS_USERS)")
    cc = sub.add_parser("config-check", help="validate a TOML configuration (configs/*.toml) and print the effective values"); cc.add_argument("path")
    dc = sub.add_parser("data-check", help="validate a real-data file before use"); dc.add_argument("kind", choices=["units", "ratings", "relays", "telemetry", "authorisation", "emission-factors", "disturbance"]); dc.add_argument("path")
    dt_ = sub.add_parser("data-templates", help="write the data templates (rows flagged EXAMPLE-SYNTHETIC) into a directory"); dt_.add_argument("directory", nargs="?", default="data_templates")
    hr = sub.add_parser("hil-run", help="drive the analog outputs from the configured backend with the ne39 power-flow signals (bare-metal / dry run)"); hr.add_argument("--config", default="configs/dev.toml"); hr.add_argument("--seconds", type=float, default=2.0)
    rg = sub.add_parser("region", help="show or switch the region (configs/region.yaml): frequency, grid code, enabled features"); rg.add_argument("--file", default=None)
    rg.add_argument("--set", default=None, metavar="REGION", help="write REGION into the file"); rg.add_argument("--list-features", action="store_true")
    dd = sub.add_parser("demo-data", help="write the SYNTHETIC demo data set (every loader reads it) and verify it"); dd.add_argument("directory", nargs="?", default="data/demo"); dd.add_argument("--seed", type=int, default=2026)
    dm = sub.add_parser("demo", help="one-click master demo: preflight, region, synthetic data, curated acts, offline HTML report"); dm.add_argument("--region", default=None); dm.add_argument("--fast", action="store_true")
    dm.add_argument("--out", default="outputs/demo"); dm.add_argument("--no-open", action="store_true"); dm.add_argument("--serve", action="store_true", help="afterwards start the dashboard on 127.0.0.1 (needs fastapi+uvicorn)")
    tp = sub.add_parser("tick-profile", help="per-tick execution time of every hot path against the 0.5 s budget"); tp.add_argument("--quick", action="store_true")
    z = sub.add_parser("fuzz", help="black-box fuzz the protocol parsers"); z.add_argument("target", nargs="?", default="all"); z.add_argument("--iterations", type=int, default=50000); z.add_argument("--seed", type=int, default=0)
    lic = sub.add_parser("license", help="vendor tooling: keygen | issue | show (Ed25519 edition licences)"); lic.add_argument("rest", nargs=argparse.REMAINDER)
    onb = sub.add_parser("onboard", help="country onboarding: map-tags | tune-physics | sync-protection | train-local-ai"); onb.add_argument("rest", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.cmd == "license":
        from gridos.licensing.cli import main as _lic_main
        return _lic_main(a.rest)
    if a.cmd == "onboard":
        from gridos.onboard.cli import main as _onb_main
        return _onb_main(a.rest)
    if a.cmd == "run":
        names = SCENARIOS if a.scenario == "all" else V07 if a.scenario == "v0.7" else V08 if a.scenario == "v0.8" else V09 if a.scenario == "spec" else V10 if a.scenario == "domains" else V11 if a.scenario == "field" else V12 if a.scenario == "central" else V13 if a.scenario == "regional" else [a.scenario]
        print(json.dumps({n: _summary(n) for n in names}, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    elif a.cmd == "v4-demo":
        from gridos.v4_demo import run_v4
        print(json.dumps(run_v4(), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    elif a.cmd == "config-check":
        from dataclasses import asdict
        from gridos.config import ConfigError, load_config
        try:
            print(json.dumps(asdict(load_config(a.path)), indent=2))
        except ConfigError as e:
            print(f"INVALID: {e}")
            return 1
    elif a.cmd == "data-check":
        from gridos.l5_intel.data_ingest import check
        r = check(a.kind, a.path)
        print(json.dumps(r, indent=2))
        return 0 if r["ok"] else 1
    elif a.cmd == "data-templates":
        from gridos.l5_intel.data_ingest import write_templates
        print("\n".join(write_templates(a.directory)))
    elif a.cmd == "hil-run":
        from gridos.config import build_driver, load_config
        from gridos.l1_twin import ne39
        from gridos.l1_twin.hil_driver import FixedStepLoop, IOMap
        from gridos.l1_twin.powerflow import ac_power_flow
        cfg = load_config(a.config)
        net = ne39.load()
        pf = ac_power_flow(net)
        v, i = complex(pf.v[0]), complex(pf.p_from[0], pf.q_from[0]) / 100.0 / abs(pf.v[0])
        d, io = build_driver(cfg), IOMap()
        loop = FixedStepLoop(cfg.hil.step_s, lambda k, t: io.frame(t, v, i), lambda k, vals: d.update(vals), cpu=cfg.hil.cpu, fifo_priority=cfg.hil.fifo_priority)
        st = loop.run(int(a.seconds / cfg.hil.step_s))
        print(json.dumps({"steps": st.steps, "overruns": st.overruns, "max_lateness_us": round(st.max_lateness_s * 1e6, 1), "pinned": st.pinned, "frames": d.stats.frames,
                          "backend_errors": d.stats.backend_errors, "saturation": d.dac.saturation_report()}, indent=2))
        d.close()
    elif a.cmd == "forecast":
        from gridos.l5_intel.regions import REGIONS
        from gridos.l5_intel.forecast import evaluate_models
        codes = [c for c in REGIONS if c != "KSA"] if a.region == "all" else [a.region]
        for c in codes:
            print(c, evaluate_models(REGIONS[c], tuple(a.models.split(","))), "(MAPE %, synthetic data)")
    elif a.cmd == "render":
        from .render import render_demo
        render_demo(a.out, a.seconds, a.fps)
        print("wrote", a.out)
    elif a.cmd == "video-v2":
        from .video_v2 import render_demo_v2
        render_demo_v2(a.out, a.seconds, a.fps)
        print("wrote", a.out)
    elif a.cmd == "acts":
        from .acts import ACT_SCRIPT
        for x in ACT_SCRIPT:
            print(f"{x['start']:>3}-{x['end']:<3}s  panel={x['panel']:<10} {x['title']}\n          {x['narration']}")
    elif a.cmd == "user-add":
        import getpass
        import os
        from gridos.api.auth import AuthError, UserStore
        path = a.users or os.environ.get("GRIDOS_USERS")
        if not path:
            raise SystemExit("give --users FILE or set GRIDOS_USERS")
        pw = os.environ.get("GRIDOS_NEW_PASSWORD") or getpass.getpass("password: ")
        try:
            UserStore(path).add(a.name, pw, a.role)
        except AuthError as e:
            raise SystemExit(f"error: {e}")
        print(f"user {a.name} ({a.role}) written to {path}")
    elif a.cmd == "region":
        from gridos import regionconf as R
        if a.list_features:
            for k, (mods, scs, what) in R.FEATURES.items():
                print(f"{k:26s} {what}  [scenarios: {', '.join(scs)}]")
            return 0
        path = a.file or str(R.Path(R.__file__).resolve().parents[2] / "configs" / "region.yaml")
        if a.set:
            import re
            R.build(a.set)                                           # validates the name first
            txt = R.Path(path).read_text(encoding="utf-8") if R.Path(path).exists() else "REGION: INDIA\n"
            txt = re.sub(r"(?m)^REGION:.*$", f"REGION: {a.set.upper()}", txt) if re.search(r"(?m)^REGION:", txt) else f"REGION: {a.set.upper()}\n" + txt
            R.Path(path).write_text(txt, encoding="utf-8")
        cfg = R.load_region_config(path)
        info = R.activate(cfg)
        print(json.dumps({"file": path, **info}, indent=2))
    elif a.cmd == "demo-data":
        from gridos.demo import data as DD_
        man = DD_.generate(a.directory, a.seed)
        bad = 0
        for name, ok, detail in DD_.verify(a.directory):
            bad += not ok
            print(f"{'OK  ' if ok else 'FAIL'} {name:40s} {detail}")
        print(f"{len(man['files'])} files in {a.directory} (ALL SYNTHETIC); {bad} failed")
        return 1 if bad else 0
    elif a.cmd == "demo":
        from gridos.demo.master import main as demo_main
        return demo_main(["--out", a.out] + (["--region", a.region] if a.region else []) + (["--fast"] if a.fast else []) + (["--no-open"] if a.no_open else []) + (["--serve"] if a.serve else []))
    elif a.cmd == "tick-profile":
        import runpy
        import sys as _sys
        _p = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "tools" / "tick_profile.py")
        _sys.argv = [_p] + (["--quick"] if a.quick else [])
        runpy.run_path(_p, run_name="__main__")
    elif a.cmd == "fuzz":
        from . import fuzz as F, fuzz_targets as T
        bad = 0
        for n in (T.ALL if a.target == "all" else [a.target]):
            r = F.run(T.ALL[n](), a.iterations, a.seed)
            bad += len(r.findings)
            print(f"{n:12s} {r.iterations:>8} runs {r.seconds:6.1f}s  findings: {len(r.findings)}")
            for f_ in r.findings[:3]:
                print("   ", f_[0], f_[1][:120])
        return 1 if bad else 0
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("gridos.api.app:app", host="0.0.0.0", port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
