"""CLI scenarios for the sixth-round note (V3.0 architecture, generation stages, losses/theft, Africa/EU/EV cases). ``gridos run field`` runs all;
details and the list of claims that were corrected or not implemented: docs/FIELD_AND_GENERATION.md."""
from __future__ import annotations

import math
import time

import numpy as np

V11 = ["layer-bus", "did-zkp", "meter-tamper", "differential-grid", "billing-settlement", "phase-reactive", "preemptive-solar", "hydro-sinks", "ev-shaping",
       "der-gateway", "thermal-routing", "expansion-plan", "deployment-profiles"]


def _r(x, n=3):
    return round(float(x), n)


def summary(name: str) -> dict:
    return globals()["_" + name.replace("-", "_")]()


def _layer_bus() -> dict:
    from gridos.interlayer.bus import Bus, BusError, fault_bypass_latency
    free = fault_bypass_latency(); stalled = fault_bypass_latency({"L2", "L3", "L5"})
    b = Bus(); res = {}
    for e in (("L1", "L4"), ("L1", "L3"), ("L5", "L3"), ("L2", "L4"), ("L4", "L1")):
        try:
            b.publish(*e, "x", 1); res[f"{e[0]}->{e[1]}"] = "allowed"
        except BusError:
            res[f"{e[0]}->{e[1]}"] = "rejected"
    return {"edges": res, "fault_bypass_ms_all_layers_running": _r(free["latency_ms"], 2), "fault_bypass_ms_L2_L3_L5_stalled": _r(stalled["latency_ms"], 2),
            "note": "thread scheduling on this host, 1 ms periods: a software path, not a relay time; breakers themselves take 2-3 cycles"}


def _did_zkp() -> dict:
    from gridos.l2_mesh.crypto import Identity
    from gridos.l2_mesh.did_zkp import DidRegistry, issue_credential, keygen, prove, prove_one_of, verify_credential, verify_one_of, verify_proof
    x, y = keygen(); ctx = b"gateway-7|nonce-42"
    p = prove(x, y, ctx)
    keys = [keygen() for _ in range(8)]; ys = [k[1] for k in keys]
    t0 = time.perf_counter(); op = prove_one_of(keys[5][0], 5, ys, ctx); tp = time.perf_counter() - t0
    t0 = time.perf_counter(); ok_or = verify_one_of(ys, op, ctx); tv = time.perf_counter() - t0
    reg = DidRegistry(); ca = Identity("ca"); dev = Identity("meter-17"); reg.register(ca); d = reg.register(dev)
    cred = issue_credential(ca, d.did, {"role": "meter", "feeder": "F3"}, 0.0, 1000.0, "c1")
    good = verify_credential(cred, reg, 500.0, {"role": "meter"})
    reg.revoked.add("c1")
    return {"schnorr_valid": verify_proof(y, p, ctx), "replayed_to_other_verifier": verify_proof(y, p, b"gateway-8|nonce-42"), "wrong_secret": verify_proof(y, prove(x + 1, y, ctx), ctx),
            "one_of_8_valid": ok_or, "one_of_8_other_context": verify_one_of(ys, op, b"other"), "prove_ms": _r(tp * 1e3, 1), "verify_ms": _r(tv * 1e3, 1),
            "credential_ok": good, "credential_after_revocation": verify_credential(cred, reg, 500.0)[1], "did": d.did,
            "note": "textbook sigma protocols over the RFC 3526 2048-bit group; no audit, not constant time"}


def _meter_tamper() -> dict:
    from gridos.l1_twin.smart_meter import SmartMeter
    from gridos.l2_mesh.crypto import Identity
    from gridos.l2_mesh.tamper_ledger import DisconnectPolicy, TamperLedger
    m = SmartMeter("M-1"); tl = TamperLedger(); tl.enrol(Identity("M-1"))
    for t in range(0, 100):
        cover = not (40 <= t < 50)
        b = 450.0 if 60 <= t < 70 else 2.0
        i_n = 5.0 if t >= 80 else 10.0
        m.sample(float(t), cover, b, 10.0, i_n, 2300.0)
    for e in m.events:
        tl.record(e)
    clean_bad = tl.verify_all()
    # an insider edits one stored record on this replica
    from gridos.l2_mesh.dag import Tx
    tid = tl.ids[0]; tx = tl.ledger.txs[tid]
    tl.ledger.txs[tid] = Tx(tx.tx_id, tx.issuer, tx.parents, tx.kind, {**tx.payload, "kind": "none"}, tx.ts, tx.sig, tx.seq)
    edited_bad = tl.verify_all()
    pol = DisconnectPolicy(protected={"M-hospital"})
    return {"events": [e.kind for e in m.events], "stored_records_failing_before_edit": len(clean_bad), "stored_records_failing_after_insider_edit": len(edited_bad),
            "disconnect_ordinary_consumer": pol.may_request("M-1", "residential", m.events, 100.0), "disconnect_hospital": pol.may_request("M-hospital", "hospital", m.events, 100.0),
            "disconnect_one_indicator_only": pol.may_request("M-2", "residential", m.events[:1], 100.0),
            "note": "the meter reports; cutting supply is a separate command that must pass the zero-trust gate (two-person for protected classes)"}


def _differential_grid() -> dict:
    from gridos.l5_intel.differential import GridTree, Node, analyse, line_balance, technical_loss_kwh
    t = GridTree(); t.add(Node("sub", None, 0.2, r_ohm=0.6, kv=11, pf=0.9))
    for f in range(3):
        t.add(Node(f"feeder{f}", "sub", 0.5, r_ohm=1.2, kv=11, pf=0.9))
        for d in range(6):
            t.add(Node(f"dt{f}{d}", f"feeder{f}", 1.0))
    N = 96 * 7; rng = np.random.default_rng(0); dt = {f"dt{f}{d}": 40 + 15 * np.sin(np.linspace(0, 14 * np.pi, N)) + rng.normal(0, 1, N) for f in range(3) for d in range(6)}

    def build(theft):
        e = dict(dt)
        for f in range(3):
            ein = sum(dt[f"dt{f}{d}"] for d in range(6)); e[f"feeder{f}"] = ein + technical_loss_kwh(ein, t.nodes[f"feeder{f}"], 0.25) + (theft if f == 1 else 0.0)
        s = sum(e[f"feeder{f}"] for f in range(3)); e["sub"] = s + technical_loss_kwh(s, t.nodes["sub"], 0.25)
        return e
    out = {}
    for th in (0.0, 1.5, 3.0, 8.0):
        r = analyse(t, build(th)); out[f"theft_{th}_kwh_per_15min_on_feeder1"] = [(x.node, _r(x.ratio, 1)) for x in r]
    e = build(0.0); loss = float(technical_loss_kwh(e["feeder0"], t.nodes["feeder0"], 0.25).sum())
    return {"detection": out, "feeder0_technical_loss_kwh_per_week": _r(loss, 1), "feeder0_energy_kwh_per_week": _r(e["feeder0"].sum(), 0),
            "line_100_sent_80_received": {k: (_r(v, 3) if isinstance(v, float) else v) for k, v in line_balance(100, 80, 2.0, 33, 0.9, 1.0).items()},
            "note": "the flagged unit is the unmetered span between two meters, with a ratio to the meter-class uncertainty; a 40/500 gap is NOT all theft: the I^2R part is subtracted first; 1.5 kWh/interval (0.6 %) is below what class 0.5/1.0 meters can resolve"}


def _billing_settlement() -> dict:
    from gridos.l5_intel.billing_anomaly import ConsumptionModel
    from gridos.l5_intel.settlement import Tariff, measure_and_verify, prosumer_bill
    rng = np.random.default_rng(1); days = 365
    temp = 26 + 10 * np.sin(2 * np.pi * (np.arange(days) - 100) / 365) + rng.normal(0, 1.5, days); wd = np.arange(days) % 7
    kwh = 20000 + 900 * np.maximum(temp - 24, 0) + 300 * (wd < 5) + rng.normal(0, 250, days)
    m = ConsumptionModel().fit(temp[:300], wd[:300], kwh[:300])
    tt = temp[300:].copy(); tt[20:] = 42.0; kk = kwh[300:].copy(); kk = 20000 + 900 * np.maximum(tt - 24, 0) + 300 * (wd[300:] < 5) + rng.normal(0, 250, len(tt)); kk[25:] *= 0.80
    det = m.detect(tt, wd[300:], kk)
    healthy = m.detect(tt, wd[300:], 20000 + 900 * np.maximum(tt - 24, 0) + 300 * (wd[300:] < 5) + rng.normal(0, 250, len(tt)))
    # shared savings: loss series vs temperature and load; the retrofit cuts loss by 6 %
    n = 24; X = np.column_stack([np.ones(n), rng.uniform(50, 100, n), rng.uniform(20, 45, n)]); y = X @ np.array([100.0, 3.0, 2.0]) + rng.normal(0, 12, n)
    mm = 12; Xr = np.column_stack([np.ones(mm), rng.uniform(50, 100, mm), rng.uniform(20, 45, mm)]); yr_true = Xr @ np.array([100.0, 3.0, 2.0]) + rng.normal(0, 12, mm)
    big = measure_and_verify(X, y, Xr, yr_true * 0.94, 7.0, 0.15); none = measure_and_verify(X, y, Xr, yr_true * 0.995, 7.0, 0.15)
    imp = [0.2] * 17 + [1.8] * 5 + [0.2] * 2; exp = [0.0] * 8 + [2.5] * 8 + [0.0] * 8
    return {"billing_anomaly": {"first_alarm_day_after_drop": None if det["first_alarm_day"] is None else det["first_alarm_day"] - 25, "shortfall_pct": _r(det["mean_shortfall_pct"], 1), "false_alarm_on_healthy": healthy["first_alarm_day"] is not None},
            "shared_savings_6pct_cut": {k: (_r(v, 2) if isinstance(v, float) else v) for k, v in big.items() if k in ("saving_units", "uncertainty_units", "fee", "significant", "cv_rmse_pct")},
            "shared_savings_0.5pct_cut": {k: (_r(v, 2) if isinstance(v, float) else v) for k, v in none.items() if k in ("saving_units", "uncertainty_units", "fee", "significant")},
            "prosumer": {m_: {k: str(v) for k, v in prosumer_bill(imp, exp, Tariff(), m_).items()} for m_ in ("net_billing", "net_metering")},
            "note": "a billed drop at 42 C is an anomaly to inspect, not proof of theft (outage, closure, rooftop solar); the fee is charged on savings minus their uncertainty"}


def _phase_reactive() -> dict:
    from gridos.l4_ai.phase_balance import Load, balance, phase_theft_screen
    from gridos.l4_ai.reactive import BankController, kvar_needed, loss_ratio, pf, resonance_order, statcom_setpoint
    L = [Load("a", 30, 0), Load("b", 32, 0), Load("c", 25, 1), Load("d", 20, 1), Load("e", 40, 2, movable=False), Load("f", 31, 2)]
    r = balance(L)
    note_only = balance([Load("a", 62, 0, movable=False), Load("b", 45, 1, movable=False), Load("c", 71, 2, movable=False)])
    b = BankController(); pfs = [_r(b.update(t, 400, 300)["pf"], 3) for t in (0, 5, 10, 200)]
    return {"phase": {"before_A": r["before"], "after_A": [_r(v, 1) for v in r["after"]], "moves": r["moves"], "unbalance_before_pct": _r(r["unbalance_before_pct"], 1), "unbalance_after_pct": _r(r["unbalance_after_pct"], 1),
                      "neutral_before_A": _r(r["neutral_before_a"], 1), "neutral_after_A": _r(r["neutral_after_a"], 1), "copper_loss_factor": [_r(r["loss_factor_before"], 3), _r(r["loss_factor_after"], 3)]},
            "no_phase_selector_hardware": {"moves": note_only["moves"], "limit": note_only["limit"]},
            "phase_theft_screen": [{"phase": p["phase"], "flag": p["flag"]} for p in phase_theft_screen([1000, 1000, 1000], [960, 960, 840])],
            "capacitor_bank": {"pf_over_time": pfs, "log": b.log, "kvar_needed_for_0.97": _r(kvar_needed(400, 300, 0.97), 1), "loss_ratio_after": _r(loss_ratio(400, 300, 100), 3),
                               "resonance_order_500kvar_on_10MVA": _r(resonance_order(10000, 500), 2)},
            "statcom_setpoint_kvar": _r(statcom_setpoint(300, 400, 150), 1),
            "note": "moving loads needs a phase selector at the transformer or consumer: a substation panel cannot reach LV phases; a hooked load is not movable and is caught by the per-phase balance; target PF 0.97 (1.0 would risk leading)"}


def _preemptive_solar() -> dict:
    from gridos.l5_intel.preemptive_dispatch import Plant, curtailment_floor, run_day, sunny_day
    pl = Plant(thermal_mw=700, thermal_min_frac=0.35, thermal_ramp_pct_min=0.8, flex_mw=80, flex_mwh=150)
    d, s = sunny_day(peak_mw=450, demand_base=640, demand_swing=130)
    rng = np.random.default_rng(1); fc = s * (1 + rng.normal(0, 0.15, len(s)))
    a = run_day(pl, d, s, s, 1); b = run_day(pl, d, s, fc, 24); c = run_day(pl, d, s, s, 24)
    pl45 = Plant(thermal_mw=700, thermal_min_frac=0.45, thermal_ramp_pct_min=0.8, flex_mw=80, flex_mwh=150)
    a45 = run_day(pl45, d, s, s, 1)
    f35, f45 = curtailment_floor(pl, d, s), curtailment_floor(pl45, d, s)
    fm = lambda r: {"curtailed_mwh": _r(r["curtailed_mwh"], 0), "unserved_mwh": _r(r["unserved_mwh"], 1)}
    return {"solar_mwh_available": _r(a["solar_mwh"], 0), "reactive": fm(a), "forecast_perfect": fm(c), "forecast_15pct_error": fm(b), "floor_without_flex_absorption_mwh": {"thermal_min_35pct": _r(f35, 0), "thermal_min_45pct": _r(f45, 0)},
            "reactive_curtailed_at_45pct_min": _r(a45["curtailed_mwh"], 0),
            "note": "curtailment is set by the thermal minimum: the LP result sits just below the no-flex floor (the 80 MW / 150 MWh flexible plant absorbs a little), and foresight does not change it; it only removes part of the evening-ramp unserved energy. To cut solar waste: lower the minimum load, add storage, export or flexible demand, not a better forecast"}


def _hydro_sinks() -> dict:
    from gridos.l4_ai.surplus_sinks import HydroUnit, Sink, TRANSITIONS, plan_around_baseload, plan_pumping
    u = HydroUnit("psp", 150, "fixed"); ready = u.command("PUMP", 0.0)
    plan = plan_pumping([0] * 20 + [160] * 30 + [0] * 20, 300, HydroUnit("p", 150, "fixed"))
    sinks = [Sink("pumped_storage", 150, 30, 0.75, 400.0, 0), Sink("electrolyser", 80, 40, 0.65, 1e9, 1), Sink("dump_load", 400, 1e9, 1.0, 1e9, 9)]
    demand = [900.0] * 30 + [520.0] * 30
    trip = plan_around_baseload(1000.0, demand, sinks, 60.0, trip_at=30, export_lost_mw=300.0)
    return {"gen_to_pump_seconds_fixed_speed": TRANSITIONS["fixed"][("GEN", "PUMP")], "variable_speed": TRANSITIONS["variable"][("GEN", "PUMP")], "pump_available_at_s": ready,
            "power_at_100s_mw": u.power_mw(100.0), "power_at_430s_mw": u.power_mw(430.0), "command_plan_for_surplus_window_s": plan,
            "baseload_1000MW_export_trip_300MW": {"worst_unabsorbed_mw": _r(trip["worst_unabsorbed_mw"], 1), "command_to_reactor": trip["command_to_reactor"]},
            "note": "a pump-turbine changes mode in minutes, not milliseconds, so the schedule starts early from the forecast; GRID-OS never commands a reactor (plant protection acts first), it provides sinks"}


def _ev_shaping() -> dict:
    from gridos.l2_mesh.crypto import Identity
    from gridos.l4_ai.ev_shaping import EV, check_token, run, sign_token
    evs = [EV(f"ev{i}", need_kwh=25, arrive_h=18 + 0.1 * i, depart_h=30, max_kw=7.4) for i in range(30)]
    base = [55 + 30 * math.sin(math.pi * (i * 0.25) / 12) for i in range(48)]
    unc = run(evs, base, 150.0, coordinated=False, t0_h=18); co = run(evs, base, 150.0, coordinated=True, t0_h=18)
    tight = run(evs, base, 100.0, coordinated=True, t0_h=18)
    ident = Identity("shaper"); tok = sign_token(ident, "ev0", 3.2, 20.0, 0.25)
    forged = {**tok, "kw": 7.4}
    return {"limit_kw": 150, "uncoordinated": {"peak_kw": _r(unc["peak_kw"], 1), "periods_over_limit": unc["over_limit_periods"]}, "coordinated": {"peak_kw": _r(co["peak_kw"], 1), "periods_over_limit": co["over_limit_periods"], "unmet_kwh": _r(co["unmet_kwh"], 2), "jain": _r(co["jain_fairness"], 3)},
            "limit_100kw": {"unmet_kwh": _r(tight["unmet_kwh"], 1), "vehicles_unmet": tight["vehicles_unmet"], "peak_kw": _r(tight["peak_kw"], 1)},
            "token": {"valid_kw": check_token(ident.public, tok, 20.1), "forged_kw": check_token(ident.public, forged, 20.1), "expired_kw": check_token(ident.public, tok, 21.0)},
            "note": "the owner does not notice only while every vehicle still reaches its energy by departure (unmet_kwh = 0); at 100 kW some cannot, and the report says so"}


def _der_gateway() -> dict:
    from gridos.l1_twin.der_gateway import V2GController, freq_watt, ieee519_ok, limit_apparent, thd_percent, volt_var
    fs = 10000.0; t = np.arange(int(fs * 0.2)) / fs
    clean = np.sin(2 * np.pi * 50 * t); dirty = clean + 0.06 * np.sin(2 * np.pi * 250 * t) + 0.04 * np.sin(2 * np.pi * 350 * t)
    v = V2GController(soc=0.9, depart_h=8.0, need_soc_at_depart=0.8)
    g1 = v.command(7.4, 1.0, 1.0)
    v2 = V2GController(soc=0.5, depart_h=2.0, need_soc_at_depart=0.8)
    g2 = v2.command(7.4, 1.0, 1.0)
    return {"volt_var_pu": {x: _r(volt_var(x), 3) for x in (0.90, 0.95, 1.00, 1.05, 1.10)}, "freq_watt_pu": {f: _r(freq_watt(f), 3) for f in (50.0, 50.1, 50.5, 51.0)},
            "apparent_limit": limit_apparent(90.0, 60.0, 100.0), "thd_clean_pct": _r(thd_percent(clean, fs), 3), "thd_distorted_pct": _r(thd_percent(dirty, fs), 2), "ieee519_ok_distorted_0.4kV_with_6pct_5th_harmonic": ieee519_ok(thd_percent(dirty, fs), 0.4, {5: 6.0, 7: 4.0}),
            "v2g": {"high_soc_long_time_kw": _r(g1, 2), "needs_charge_before_departure_kw": _r(g2, 2)}, "note": "standard curve shapes and a controller model; no inverter or standards conformance test was run"}


def _thermal_routing() -> dict:
    from gridos.common.types import EnergyPacket, GenKind, Priority
    from gridos.l1_twin.components import Generator, LoadBlock
    from gridos.l1_twin.area import Area
    from gridos.l1_twin.dlr import Conductor
    from gridos.l1_twin.grid import GridTwin, Tie
    from gridos.l3_packets.router import EnergyRouter
    from gridos.l3_packets.thermal_routing import LineSpec, thermal_caps

    def twin():
        tw = GridTwin()
        for n, g, ld in (("A", 1000, 100), ("B", 100, 600), ("C", 100, 100)):
            a = Area(n); a.generators = [Generator(f"{n}-g", GenKind.THERMAL, g, inertia_h=4.0)]; a.loads = [LoadBlock(f"{n}-l", ld, Priority.NORMAL)]; tw.add_area(a)
        tw.add_tie(Tie("A", "B", 500, "AC", 100)); tw.add_tie(Tie("A", "C", 500, "AC", 100)); tw.add_tie(Tie("C", "B", 500, "AC", 100))
        return tw
    drake = Conductor()
    specs = [LineSpec("A", "B", drake, 220.0, circuits=1), LineSpec("A", "C", drake, 220.0, circuits=2), LineSpec("C", "B", drake, 220.0, circuits=2)]
    out = {}
    for label, w in (("cool_night", (15.0, 2.0, 0.0)), ("hot_noon", (48.0, 0.3, 1000.0))):
        r = EnergyRouter(twin()); caps = thermal_caps(r, specs, w)
        pk = EnergyPacket("A", "B", 450.0, 900.0)
        res = r.route([pk], {"A": 900.0}, None); out[label] = {"thermal_mw_A_B": _r(caps[("A", "B")][1], 1), "usable_mw_A_B": _r(caps[("A", "B")][2], 1), "delivered_mw": _r(res.delivered_mw, 1), "direct_flow_mw": _r(res.edge_flow_mw.get(("A", "B"), 0.0), 1),
                                                                                    "via_C_mw": _r(res.edge_flow_mw.get(("A", "C"), 0.0), 1)}
    out["note"] = "static nameplate 500 MW vs the IEEE 738 steady-state limit of one Drake-class circuit at 220 kV: the router moves the excess to the A-C-B path when the direct line is hot"
    return out


def _expansion_plan() -> dict:
    from gridos.l5_intel.expansion import plan
    rows = [plan(growth=g) for g in (0.0, 0.3, 0.6)]
    return {f"growth_{int(r['growth'] * 100)}pct": {k: _r(v, 0) for k, v in r.items() if k in ("solar_mw", "line_mw", "battery_mw", "battery_mwh", "unserved_mwh_y", "curtailed_mwh_y")} for r in rows} | {"note": "illustrative costs and profiles, two typical days; the structure (line vs battery vs solar as demand grows) is the result"}


def _deployment_profiles() -> dict:
    from gridos.profiles import capabilities
    return {"control_room_only_with_meters": capabilities({"feeder_meter", "dt_meter", "smart_meter"}), "with_dt_edge_hardware": capabilities({"feeder_meter", "dt_meter", "smart_meter", "phase_selector", "microcontroller", "temperature_sensor"})}
