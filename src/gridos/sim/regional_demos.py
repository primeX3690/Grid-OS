"""CLI scenarios for the tenth-round regional plug-ins (refinery micro-grid, Monte Carlo disturbances, non-firm connections, DERMS/VPP, transformer thermal twin, desalination,
AT&C/DSM, wildfire PSPS, regional compliance, OCPP, data-centre DR, curtailment with negative prices). ``gridos run regional`` runs all; verdicts in docs/REGIONAL.md."""
from __future__ import annotations

from datetime import datetime

import numpy as np

V13 = ["refinery-islanding", "mc-disturbance", "flex-connection", "vpp-derms", "transformer-thermal", "desalination", "atc-loss", "wildfire-psps", "regional-compliance",
       "ocpp-smart-charging", "dc-demand-response", "curtailment-negative-price", "cerc-dsm", "refinery-dynamic", "ocpp201-iso15118"]


def _r(x, n=3):
    return round(float(x), n)


def summary(name: str) -> dict:
    return globals()["_" + name.replace("-", "_")]()


def _refinery_islanding() -> dict:
    from gridos.l4_ai.refinery_islanding import compare, example_refinery, fast_shed_amount
    isl = example_refinery(); r = compare(isl)
    row = lambda v: {"blackout": v["blackout"], "trip_time_s": v["trip_time_s"], "nadir_hz": _r(v["nadir_hz"], 2), "shed_mw": v["shed_mw"], "load_kept_mw": v["load_kept_mw"], "shed_loads": v["shed_loads"]}
    return {"site": {"gen_mw": sum(g.p_mw for g in isl.gens), "import_mw": isl.p_import_mw, "headroom_mw": isl.headroom_mw, "h_eq_s": _r(isl.h_eq, 2)},
            "precomputed_fast_shed_mw": _r(fast_shed_amount(isl), 1), "none": row(r["none"]), "ufls": row(r["ufls"]), "fast": row(r["fast"]),
            "note": "reduced single-machine model; critical loads (priority 0) are never shed; a real site needs a dynamic study with machine and motor models"}


def _mc_disturbance() -> dict:
    from dataclasses import replace
    from .montecarlo import MCConfig, compare
    out = {}
    for label, cfg in (("moderate", MCConfig(n=200, t_end_s=600)), ("low_inertia_stress", replace(MCConfig(n=200, t_end_s=600), h_s=2.0, headroom_pu=0.10, cloud_depth_pu=0.12, unit_trip_pu=0.07, unit_trip_prob=0.5))):
        r = compare(cfg, bess_mw_pu=0.06)
        out[label] = {"p_below_ufls": {"no_storage": r["no_storage"]["p_below_ufls"], "with_storage": r["with_storage"]["p_below_ufls"]},
                      "nadir_p5_hz": {"no_storage": _r(r["no_storage"]["nadir_hz"]["p5"], 2), "with_storage": _r(r["with_storage"]["nadir_hz"]["p5"], 2)},
                      "p_below_47_5_collapse": {"no_storage": r["no_storage"]["p_below_47_5"], "with_storage": r["with_storage"]["p_below_47_5"]},
                      "paired_gain_hz": {k: _r(v, 3) for k, v in r["paired_nadir_gain_hz"].items()}}
    return {"runs_per_case": 200, **out, "note": "disturbance sizes, inertia and headroom are inputs; this is a distribution for those inputs, not a forecast for a real grid"}


def _flex_connection() -> dict:
    from gridos.l3_packets.flex_connection import User, allocate, energy_report, reinforcement_avoided_mw
    T = 48; t = np.arange(T) / 2; sol = np.clip(np.sin((t - 6) / 12 * np.pi), 0, None)
    users = [User("wind_firm", "gen", np.full(T, 6.0), firm=True, rank=0), User("solar_A", "gen", 8 * sol, rank=1), User("solar_B", "gen", 8 * sol, rank=2),
             User("ev_hub", "load", np.where((t > 18) & (t < 23), 5.0, 1.0), rank=3), User("town", "load", np.full(T, 3.0), firm=True)]
    out = {}
    for mode in ("lifo", "pro_rata"):
        r = allocate(users, 10.0, 8.0, mode); rep = energy_report(users, r)
        out[mode] = {"limit_violations": r["limit_violations"], "peak_export_mw": _r(r["net_mw"].max(), 2), "curtailed_pct": {k: _r(v["curtailed_pct"], 1) for k, v in rep.items() if v["curtailed_pct"] > 0}}
    return {"export_limit_mw": 10, "import_limit_mw": 8, **out, "firm_for_all": reinforcement_avoided_mw(users, 10.0, 8.0), "note": "firm users are never curtailed; the limit is respected in every period"}


def _vpp_derms() -> dict:
    from gridos.l4_ai.derms_vpp import Asset, aggregate, dispatch
    A = [Asset("bess1", "bess", 5, 5, 13, 8, 1.3), Asset("ev_a", "ev", 7, 7, 60, 20, 5, need_kwh=30, depart_in_h=3), Asset("ev_b", "ev", 7, 7, 60, 40, 5, v2g_ok=True, need_kwh=5, depart_in_h=8),
         Asset("pv1", "pv", 0, 0, p_now_kw=4), Asset("hvac", "load", 3, 0, p_now_kw=3), Asset("stale_bess", "bess", 5, 5, 13, 8, 1.3, last_seen_s=-500)]
    env = aggregate(A, 0.25, 0.0); up = dispatch(A, 12, 0.25, 0.0); down = dispatch(A, -60, 0.25, 0.0)
    return {"envelope_kw": {k: _r(v, 1) for k, v in env.items() if k.startswith("p_")}, "assets_in_envelope": f"{env['assets_in_envelope']}/{env['assets_total']} (stale asset excluded)",
            "up_12kw": {"delivered": _r(up["delivered_kw"], 2), "shortfall": _r(up["shortfall_kw"], 2)}, "down_60kw": {"delivered": _r(down["delivered_kw"], 2), "shortfall": _r(down["shortfall_kw"], 2)},
            "note": "EV departure energy is protected by the latest-start rule; V2G only with owner consent and only above the trip need"}


def _transformer_thermal() -> dict:
    from gridos.l1_twin.transformer_thermal import Rating, ageing_rate, max_k_for_hot_spot, steady_state, transfer_plan
    rt = Rating(); s20, s50 = steady_state(rt, 1.0, 20.0), steady_state(rt, 1.0, 50.0)
    base = steady_state(rt, 0.6, 50.0)
    units = {"T1": (rt, steady_state(rt, 0.9, 48.0)), "T2": (Rating(), steady_state(rt, 0.4, 48.0))}
    plan = transfer_plan(units, {"T1": 38.0, "T2": 16.0}, 48.0, 3.0)
    return {"rated_load": {"20C": {"hot_spot_c": _r(s20.hot_spot, 1), "ageing_x": _r(ageing_rate(s20.hot_spot), 1)}, "50C": {"hot_spot_c": _r(s50.hot_spot, 1), "ageing_x": _r(ageing_rate(s50.hot_spot), 1)}},
            "max_k_for_120C_4h_at_50C": _r(max_k_for_hot_spot(rt, 50.0, 120.0, 4.0, base), 3),
            "transfer": {"feasible": plan["feasible"], "moves_mw": _r(sum(m[2] for m in plan["moves"]), 1), "load_mw": plan["load_mw"], "peak_hot_spot_c": {k: _r(v, 1) for k, v in plan["peak_hot_spot_c"].items()}},
            "note": "IEC 60076-7 form with typical constants; use the test-report values of the real unit. Rated load at 50 C ambient ages the paper ~32x faster than at 20 C"}


def _desalination() -> dict:
    from gridos.l4_ai.water_energy import Plant, schedule
    pl = Plant(); T = 24; d = np.full(T, 14000.0); h = np.arange(T)
    price = np.where(h < 6, 40.0, np.where(h < 10, 25.0, np.where(h < 16, 10.0, np.where(h < 18, 30.0, 80.0))))
    cap = np.where(h >= 18, 45.0, 80.0)
    r = schedule(pl, d, price, cap); inf = schedule(pl, d, price, np.where(h >= 18, 30.0, 80.0))
    return {"feasible": r["feasible"], "cost_vs_flat": {"optimised": _r(r["cost"], 0), "flat": _r(r["flat_cost"], 0)}, "evening_power_mw": _r(r["power_mw"][18:].max(), 1), "evening_cap_mw": 45,
            "midday_peak_mw": _r(r["power_mw"].max(), 1), "flat_mw": _r(r["flat_peak_mw"], 1), "water_served_m3": r["water_served_m3"], "cap_below_min_turndown_feasible": inf["feasible"],
            "note": "the cheap-energy plan RAISES the midday peak (all trains full) to cut the evening draw; the saving comes only from reservoir hours and allowed turn-down"}


def _atc_loss() -> dict:
    from gridos.l5_intel.atc_loss import Band, atc, decompose, settle
    d = decompose(1_000_000, 850_000, 60_000, 6_000_000, 5_520_000)
    s = settle([100.0, 100.0, 100.0], [120.0, 90.0, 100.0], "4.00", [Band(0, 0.10, 0.0), Band(0.10, 0.15, 1.0), Band(0.15, None, 3.0)], [Band(0, 0.10, 0.0), Band(0.10, None, 0.5)])
    return {"atc": {k: _r(v, 2) for k, v in d.items() if isinstance(v, float)}, "settlement_total_example": str(s["total"]), "settlement_blocks": [str(b["charge"]) for b in s["blocks"]],
            "note": "technical loss comes from the line model; commercial is the residual, to be verified in the field. Settlement bands are inputs (example bands, not a regulator's table)"}


def _wildfire_psps() -> dict:
    from gridos.l4_ai.wildfire_psps import Segment, isolation_plan
    S = [Segment("sub", None, 0, 0, 8, 40, 10, 0.1, 0.2), Segment("trunk", "sub", 0, 0, 12, 35, 9, 0.3, 0.6, 4000), Segment("hill_A", "trunk", 800, 12, 26, 14, 5, 0.9, 1.0, 3000),
         Segment("town", "trunk", 5000, 120, 10, 38, 11, 0.2, 0.4, 20000), Segment("hill_B", "hill_A", 300, 2, 28, 12, 4, 0.9, 1.0, 1000)]
    p = isolation_plan(S, ties={"hill_B": "feeder2"}, tie_spare_kw={"feeder2": 0})
    q = isolation_plan(S, ties={"hill_B": "feeder2"}, tie_spare_kw={"feeder2": 5000})
    return {"scores": {k: _r(v, 2) for k, v in p["scores"].items()}, "open_switches": p["open_switches"], "customers_off": p["customers_off"], "critical_off": p["critical_customers_off"],
            "all_high_risk_dead": p["every_high_risk_segment_dead"], "modes": p["modes"], "town_energised": "town" not in p["de_energised"],
            "note": "risk score is an uncalibrated heuristic; opening a head switch drops the whole downstream subtree, so the plan reports customers and critical customers dropped"}


def _regional_compliance() -> dict:
    from gridos.l5_intel.regional_compliance import check, gdpr_breach_deadline, nis2_deadlines
    gcc_bad = {"region": "GCC", "country": "AE", "hosting": "public_cloud", "endpoints": [{"name": "analytics", "country": "IE", "carries": "telemetry"}], "encryption": {"in_transit": True, "at_rest": True, "control_links": True}}
    eu_ok = {"region": "EU", "country": "DE", "hosting": "on_prem", "eu_eea_countries": ["DE", "FR"], "endpoints": [{"name": "hub", "country": "DE", "carries": "personal"}],
             "encryption": {"in_transit": True, "at_rest": True, "control_links": True}, "personal_data": {"meter_ids_pseudonymised": True, "retention_days": 730, "dpia_done": True},
             "incident": {"contact_defined": True, "process_tested": True}, "supply_chain": {"sbom": True, "signed_releases": True}}
    us_bad = {"region": "US", "country": "US", "hosting": "on_prem", "endpoints": [], "encryption": {"in_transit": True, "at_rest": True, "control_links": True}, "access": {"mfa": True, "esp_defined": True}}
    t0 = datetime(2026, 11, 25, 9, 0)
    dl = nis2_deadlines(t0)
    return {"gcc_offshore_analytics": [f["rule"] for f in check(gcc_bad)["findings"]], "eu_compliant_example": check(eu_ok)["pass"], "us_missing_intermediate_system": [f["rule"] for f in check(us_bad)["findings"]],
            "nis2_clock_from_2026-11-25_09:00": {k: v.isoformat(sep=" ") for k, v in dl.items()}, "gdpr_72h": gdpr_breach_deadline(t0).isoformat(sep=" "),
            "note": "engineering self-check; not a certification or legal advice"}


def _ocpp_smart_charging() -> dict:
    from gridos.l1_twin import ocpp
    cp = ocpp.ChargePoint(connector_max_w={1: 22000.0, 2: 11000.0})
    f1 = ocpp.set_charging_profile(0, ocpp.charging_profile(1, "ChargePointMaxProfile", 0, [(0, 30000.0)], "W"), "m1")
    f2 = ocpp.set_charging_profile(1, ocpp.token_to_profile(7.4, 900, 2, 1, 55), "m2")
    r1, r2 = cp.handle(f1, 0), cp.handle(f2, 0)
    lim_now = cp.effective_limit(1, 10); lim_after = cp.effective_limit(1, 2000)
    bad = cp.handle('[2,"x","SetChargingProfile",{"connectorId":1}]')
    return {"responses": [ocpp.parse(r1)[2], ocpp.parse(r2)[2]], "limit_w_during_profile": lim_now, "limit_w_after_expiry": lim_after, "malformed_payload": ocpp.parse(bad)[2:4],
            "note": "OCPP 1.6J subset; transport and security profiles are out of scope; OCPP 2.0.1 differs"}


def _dc_demand_response() -> dict:
    from gridos.datacenter.demand_response import Facility, plan
    f = Facility(it_load_mw=100.0)
    a = plan(f, 60.0, 2.0, notice_s=600.0); b = plan(f, 60.0, 2.0, notice_s=60.0); c = plan(Facility(it_load_mw=100.0, genset_hours_left=1.0), 60.0, 2.0, notice_s=600.0)
    row = lambda x: {k: _r(v, 1) for k, v in x.items() if isinstance(v, float) and k in ("deferrable_compute_mw", "battery_mw", "genset_mw", "reduction_mw", "shortfall_mw", "genset_delay_s")}
    return {"grid_draw_mw": _r(f.grid_mw, 1), "notice_10min": row(a), "notice_1min": row(b), "genset_permit_exhausted": row(c), "critical_load_touched": a["critical_load_touched"]}


def _curtailment_negative_price() -> dict:
    from gridos.l3_packets.curtailment_opt import Site, optimise
    T = 24; t = np.arange(T); g = np.clip(120 * np.sin((t - 6) / 12 * np.pi), 0, None)
    price = np.where((t >= 10) & (t <= 15), -25.0, np.where(t >= 18, 120.0, 40.0))
    out = {}
    for label, site in (("export_only", Site(export_mw=60)), ("with_battery", Site(export_mw=60, bess_mw=30, bess_mwh=120)),
                        ("battery_and_electrolyser", Site(export_mw=60, bess_mw=30, bess_mwh=120, ely_mw=40, h2_value_per_kg=3.0))):
        r = optimise(site, g, price)
        out[label] = {"revenue": _r(r["revenue"], 0), "baseline_revenue": _r(r["baseline_revenue"], 0), "curtailed_mwh": _r(r["curtailed_mwh"], 0), "h2_kg": _r(r["h2_kg"], 0), "peak_export_mw": _r(r["inj_mw"].max(), 1)}
    return {**out, "note": "hydrogen value is an input (no market price built in); electrolyser minimum load relaxed; no grid import"}


def _cerc_dsm() -> dict:
    from datetime import date
    from gridos.l5_intel import cerc_dsm as d
    nr = d.normal_rate(500.0, 450.0, 600.0)
    b = d.buyer_charge(250.0, 280.0, 49.95, nr)
    sel = d.general_seller_charge(25.0, 20.0, 49.93, 4.0)
    ws = d.ws_seller_charge(10.0, 13.0, 40.0, 3.0, "solar", date(2026, 1, 10))
    try:
        d.ws_seller_charge(10.0, 13.0, 40.0, 3.0, "solar", date(2026, 11, 26))
        refused = False
    except ValueError:
        refused = True
    return {"normal_rate_paise_kwh": nr, "buyer_1000MW_+120MW_at_49.95Hz_inr": _r(b["payable_inr"], 0), "general_seller_-20MW_at_49.93Hz_inr": _r(sel["payable_inr"], 0), "ws_solar_over_inr": _r(ws["payable_inr"], 0),
            "ws_after_2026-04-01_without_X_refused": refused, "regulation": d.REGULATION_AS_OF, "note": "tables from the notified text; RoR/MSW/ESS/infirm/forced-outage clauses not implemented; verify against the current CERC site"}


def _refinery_dynamic() -> dict:
    from gridos.l4_ai import refinery_dynamic as rd
    from gridos.l4_ai.refinery_islanding import example_refinery
    isl = example_refinery(); out = {}
    for sch in ("none", "fast", "rocof"):
        r = rd.simulate(isl, sch)
        out[sch] = {"blackout": r["blackout"], "trip_time_s": r["trip_time_s"], "nadir_hz": _r(r["nadir_hz"], 2), "shed_mw": r["shed_mw"], "angle_spread_deg": _r(r["final_angle_spread_deg"], 1), "rocof_deficit_estimate_mw": None if r["rocof_estimated_deficit_mw"] is None else _r(r["rocof_estimated_deficit_mw"], 1)}
    t = rd.contingency_table(isl, [20.0, 40.0, 60.0, 80.0])
    return {**out, "contingency_table_mw": {int(x["import_mw"]): _r(x["shed_mw"], 0) for x in t}, "note": "4 machines with own angle/speed/governor on a closed-form AVR-held bus; voltage and exciter dynamics not modelled"}


def _ocpp201_iso15118() -> dict:
    from gridos.l1_twin import iso15118 as iso, ocpp, ocpp201 as o2
    now = datetime(2026, 11, 26, 18, 0)
    st = o2.ChargingStation(evse_max_w={1: 22000.0}); st.transactions[1] = "tx-1"
    st.handle(o2.set_charging_profile(0, o2.charging_profile(1, "ChargingStationMaxProfile", 0, "Absolute", [(0, 6000.0), (3600, 12000.0)], start=now), "a"), now)
    r_tx = ocpp.parse(st.handle(o2.set_charging_profile(1, o2.charging_profile(2, "TxProfile", 1, "Relative", [(0, 11000.0)], transaction_id="tx-1"), "b"), now))[2]
    r_bad = ocpp.parse(st.handle(o2.set_charging_profile(1, o2.charging_profile(3, "TxProfile", 1, "Relative", [(0, 11000.0)]), "c"), now))[2]
    sch = iso.pmax_schedule_from_ocpp201(st.composite_schedule(1, now, 7200))
    plan = iso.ev_plan(sch, 12.0, 7200, 11000.0, np.array([4, 4, 4, 4, 1, 1, 1, 1], float), 900)
    return {"tx_profile": r_tx["status"], "tx_profile_without_transaction": r_bad["statusInfo"]["reasonCode"], "pmax_schedule_w": [(e.start_s, e.duration_s, e.p_max_w) for e in sch],
            "ev_delivered_kwh": _r(plan["delivered_kwh"], 2), "ev_shortfall_kwh": _r(plan["shortfall_kwh"], 2), "profile_valid": iso.validate_profile(plan["profile"], sch, 900)[0],
            "note": "scheduling, message, V2GTP and session logic (incl. V2G discharge planning); no bundled EXI codec, TLS or PKI: a certified 15118 stack is still required"}
