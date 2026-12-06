"""CLI scenarios for the seventh-round notes (centralised zero-install core, regional node matrix, data-centre claims, video v2 acts, live replay).
``gridos run central`` runs all; the verdict for every claim in the notes is in docs/CENTRAL_AND_VIDEO.md."""
from __future__ import annotations


import numpy as np

V12 = ["central-core", "feeder-reconfig", "dc-availability", "pv-storm", "microgrid-islanding", "resync-pll", "p2p-trading", "fdi-attack", "live-replay", "video-v2-script"]


def _r(x, n=3):
    return round(float(x), n)


def summary(name: str) -> dict:
    return globals()["_" + name.replace("-", "_")]()


def _central_core() -> dict:
    from gridos.dataplane.ingest_gateway import IngestGateway, Reading
    from gridos.l4_ai.control_envelope import LINKS, matrix
    from gridos.l5_intel.ami_vee import estimate, quality_report, usable_mask, validate
    from gridos.l5_intel.differential import Node, technical_loss_kwh
    g = IngestGateway(limits={"m1": (0, 100)}); results = [g.push(Reading("m1", 100.0, 5000, "W", 101.0)), g.push(Reading("m1", 100.0, 5.0, "kW", 101.0)), g.push(Reading("m1", 110.0, float("nan"), "kW", 111.0)),
                                                            g.push(Reading("m1", 90.0, 500000, "W", 111.0)), g.push(Reading("m1", 500.0, 1, "kW", 111.0))]
    x = np.tile(np.linspace(1, 3, 96), 5); x[100:103] = np.nan; x[200:230] = np.nan; x[300:310] = 2.0
    v, f = validate(x, 10.0, stuck_n=8); e, f2 = estimate(v, f)
    M = matrix(); central_ok = {a: [l for l, ok in d.items() if ok] for a, d in M.items()}
    # "10,000 packets out of the zonal house, 8,500 seen at the DTs: 15 % loss or theft" - how much of it is just I^2 R?
    share = {}
    for r_ohm in (0.5, 1.5, 3.0):
        n_ = Node("feeder", r_ohm=r_ohm, kv=11.0, pf=0.9)
        share[f"R={r_ohm}ohm"] = _r(100.0 * float(technical_loss_kwh(np.array([10000.0]), n_, 1.0)[0]) / 10000.0, 2)
    return {"ingest": {"accepted": results, "rejects": dict(g.rejects)}, "vee": quality_report(f2), "usable_after_gate_pct": _r(100.0 * usable_mask(f2).mean(), 1),
            "centralisable_actions_by_link": central_ok, "round_trip_ms": {l: _r(2 * LINKS[l][1] * 1e3, 0) for l in LINKS},
            "ten_thousand_in_8500_seen": {"gap_pct": 15.0, "technical_loss_pct_by_feeder_resistance_at_10MW_11kV": share,
                                          "meaning": "with a 1.5 ohm feeder the whole 15 % can be I^2 R (nothing stolen); with 0.5 ohm about 5 % is, the rest is for inspection: the gap alone proves nothing without the line model"},
            "note": "zero field install is possible only for monitoring, analytics and slow control (feeder reconfiguration, capacitor banks, meter disconnect, EV profiles); protection, load rejection and ride-through are local: round trips of 40-1200 ms miss their deadlines"}


def _feeder_reconfig() -> dict:
    from gridos.l4_ai.feeder_reconfig import Branch, Net, reconfigure, switching_plan
    def net(remote_tie=True):
        br = [Branch("s1", "S1", "a", 0.5, 0.3), Branch("s2", "a", "b", 0.5, 0.3), Branch("s3", "b", "c", 0.5, 0.3), Branch("t1", "S2", "d", 0.5, 0.3), Branch("s4", "d", "e", 0.5, 0.3),
              Branch("s5", "e", "c", 0.5, 0.3, closed=False, remote=remote_tie), Branch("s3b", "c", "c2", 0.4, 0.2)]
        loads = {"a": (300, 100), "b": (300, 100), "c": (900, 300), "d": (200, 60), "e": (200, 60), "c2": (500, 150)}
        return Net(11.0, loads, ["S1", "S2"], br)
    n = net(); r = reconfigure(n); r2 = reconfigure(n, "balance"); nr = reconfigure(net(False))
    plan = switching_plan(n, r["base_open"], r["best_open"]); plan_b = switching_plan(n, r["base_open"], r["best_open"], allow_parallel=False)
    return {"base_open": r["base_open"], "best_open": r["best_open"], "loss_kw": [_r(r["base"]["loss_kw"], 2), _r(r["best"]["loss_kw"], 2)], "loss_reduction_pct": _r(100 * (1 - r["best"]["loss_kw"] / r["base"]["loss_kw"]), 1),
            "v_min_pu": [_r(r["base"]["v_min_pu"], 4), _r(r["best"]["v_min_pu"], 4)], "source_kw_before_after_balance": {"before": {k: _r(v, 0) for k, v in r["base"]["source_kw"].items()}, "after": {k: _r(v, 0) for k, v in r2["best"]["source_kw"].items()}},
            "configurations_tried": r["configurations_tried"], "switching_make_before_break": plan, "switching_break_before_make": plan_b,
            "no_remote_tie_switch": {"improved": nr["improved"], "reason": "the tie that would be closed is not remote-controlled: the centre cannot do it"},
            "note": "balances load BETWEEN feeders through tie switches; it cannot fix phase imbalance inside a transformer"}


def _dc_availability() -> dict:
    from gridos.datacenter.availability import availability, ride_through, sensitivity_beta
    rows = {t: {k: (_r(v, 7) if k == "availability" else _r(v, 3) if isinstance(v, float) else v) for k, v in availability(t).items() if k != "topology"} for t in ("N", "N+1", "2N")}
    return {"availability": rows, "two_n_vs_common_cause_fraction_min_per_year": {str(k): _r(v, 2) for k, v in sensitivity_beta().items()},
            "ride_through_50pct_sag_200ms": {s: ride_through(0.5, 0.2, s)["ok"] for s in ("double_conversion_ups", "static_transfer_switch", "line_interactive_ups", "mechanical_ats")},
            "note": "five nines (5.26 min/year) needs a 2N chain here; N+1 gives ~7.6 min; microsecond ride-through is the UPS/STS hardware, software cannot act inside it; reliability inputs are typical planning values"}


def _pv_storm() -> dict:
    from gridos.l4_ai.renewable_coord import RampLimiter
    from gridos.sim.video_v2 import re_data
    d = re_data(); out = {}
    for label, (mw, mwh) in {"70MW_8MWh": (70, 8), "30MW_3MWh": (30, 3), "70MW_1MWh": (70, 1)}.items():
        r = RampLimiter(limit_mw_min=25.0, storage_mw=mw, storage_mwh=mwh, soc0_mwh=0.6 * mwh).run(d["raw"], 1.0)
        out[label] = {"max_ramp_mw_min_after": _r(r.out_max_ramp_mw_min, 1), "curtailed_mwh": _r(float(np.sum(r.curtailed)) / 3600.0, 3), "min_soc_mwh": _r(float(r.soc_mwh.min()), 2)}
    return {"solar_drop_pct": _r(d["drop_pct"], 0), "over_seconds": d["drop_s"], "raw_max_ramp_mw_min": _r(d["raw_ramp"], 0), "ramp_limit_mw_min": 25.0, "storage_cases": out,
            "note": "a sandstorm/cloud front takes seconds to minutes, not milliseconds; undersized storage cannot hold the ramp limit; inverter trips (ms) are a separate fault-ride-through matter; the '0.5 s' of the demo is the co-simulation step, not a protection time"}


def _microgrid_islanding() -> dict:
    from gridos.sim.video_v2 import island_data
    d = island_data()
    return {k: {"survived": v["survived"], "f_min_hz": _r(v["f_min_hz"], 2), "f_end_hz": _r(v["f_end_hz"], 2), "shed_mw": _r(v["shed_mw"], 1), "import_lost_mw": _r(v["import_lost_mw"], 1), "bess_soc_end": _r(v["bess_soc_end"], 2)} for k, v in d.items()} | {
        "note": "planned (battery takes the import before the tie opens) is seamless; unplanned dips and is held by UFLS; without storage the island collapses; zone parameters are assumed"}


def _resync_pll() -> dict:
    from gridos.l1_twin.resync import SyncWindow, inrush_pu, resync, sync_check
    r = resync(w=SyncWindow(dphi_deg=5.0)); r2 = resync(f_island0=50.3, f_grid=50.0, dphi0_deg=-90.0, w=SyncWindow(dphi_deg=5.0))
    from gridos.sim.video_v2 import resync_data
    d = resync_data()
    return {"case_island_slow": {"closed": r["closed"], "t_close_s": _r(r["t_close_s"], 2), "angle_deg": _r(r["dphi_deg"], 2), "slip_hz": _r(r["f_island_hz"] - 50.02, 3), "inrush_pu": _r(r["inrush_pu"], 2), "inrush_if_closed_at_start_pu": _r(r["inrush_if_closed_at_start_pu"], 1)},
            "case_island_fast": {"closed": r2["closed"], "t_close_s": _r(r2["t_close_s"], 2), "angle_deg": _r(r2["dphi_deg"], 2)},
            "sync_check_cases": {"in_window": sync_check(0.02, 0.03, 3.0)[1], "slip_too_big": sync_check(0.02, 0.3, 3.0)[1], "voltage_off": sync_check(0.12, 0.0, 0.0)[1], "predicted_angle": sync_check(0.0, 0.06, 9.0)[1]},
            "pll_before_after_step_hz": [_r(d["pll_f"][4900], 3), _r(d["pll_f"][-1], 3)], "note": "control-law model; the breaker time, relay and converter PLL are hardware parameters"}


def _p2p_trading() -> dict:
    from gridos.sim.video_v2 import p2p_data
    d = p2p_data(); r = d["res"]
    return {"log": d["log"], "traded_mw": _r(r["traded_mw"], 2), "unmet_mw": {k: _r(v, 2) for k, v in r["unmet_mw"].items()}, "unused_surplus_mw": r["unused_surplus_mw"], "paid_equals_received": sum(r["paid"].values()) == sum(r["received"].values()),
            "note": "every accepted trade is price-compatible and routable on the remaining link capacity (max-flow); tokens are accounting entries, not a financial instrument"}


def _fdi_attack() -> dict:
    from gridos.sim.video_v2 import fdi_data
    d = fdi_data(); a = d["agc"]
    return {"gross_attack": {"falsified": d["bad"], "alarm": bool(d["alarm"]), "removed": d["removed"], "chi2_p_after": _r(d["p_after"], 3)}, "stealth_attack": {"residual_alarm": bool(d["stealth_alarm"]), "state_shift_rad": _r(d["stealth_shift"], 3), "pmu_crosscheck_suspect": bool(d["crosscheck"]["suspect"])},
            "agc_bias_0.35Hz_one_of_three_sensors": {k: {"f_min_hz": _r(v["f_min_hz"], 3), "f_end_hz": _r(v["f_end_hz"], 3)} for k, v in a.items()},
            "note": "the settled frequencies are simulation output: the numbers in the script of the note (49.63 vs 48.93 Hz) are not reproduced and are not claimed; a stealthy attack passes the residual test by construction and needs an independent source"}


def _live_replay() -> dict:
    from gridos.sim.live_replay import campaign
    a = campaign(range(100, 160)); b = campaign(range(200, 230), theft=False); c = campaign(range(300, 330), theft=False, data_loss=False, fault=False)
    return {"theft_runs": {str(k): v for k, v in a["by_theft_fraction"].items()}, "false_flag_runs_with_data_loss_and_faults": f"{b['false_flag_runs']}/{b['runs']}", "false_flag_runs_clean": f"{c['false_flag_runs']}/{c['runs']}", "duplicates_rejected": a["duplicates_rejected"],
            "note": "random theft size/place/time, meter outages, duplicates, out-of-order delivery, feeder faults; theft of 4 % of a feeder or more is found (median 2.5 days), 1-2 % is below what class 0.5/1.0 meters resolve"}


def _video_v2_script() -> dict:
    from gridos.sim.acts_v2 import ACT_SCRIPT_V2
    from gridos.sim.video_v2 import fdi_data, forecast_data, island_data, p2p_data, re_data, resync_data
    re, fc = re_data(), forecast_data()
    return {"acts": [{"id": a["id"], "start": a["start"], "end": a["end"], "title": a["title"]} for a in ACT_SCRIPT_V2],
            "act2": {"raw_ramp_mw_min": _r(re["raw_ramp"], 0), "smoothed_ramp_mw_min": _r(re["out_ramp"], 1), "solar_drop_pct": _r(re["drop_pct"], 0)},
            "act3": {"mape_pct": _r(fc["mape"], 2), "forecast_crossing_hour": fc["first_pred_h"], "actual_crossing_hour": fc["first_actual_h"]},
            "render": "gridos video-v2 --out demo_v2.mp4 --seconds 96 --fps 8"}
