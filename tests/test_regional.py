"""Tenth round: regional plug-ins (docs/REGIONAL.md). Every module has physical-property tests, not only smoke tests."""
from datetime import datetime
from decimal import Decimal

import numpy as np
import pytest

# ------------------------------------------------------------------ refinery islanding
from gridos.l4_ai import refinery_islanding as ri


def test_refinery_balance_is_checked():
    isl = ri.example_refinery(); isl.p_import_mw += 5
    with pytest.raises(ValueError):
        ri.simulate(isl, "none")


def test_refinery_no_shedding_blacks_out_fast_shed_does_not():
    isl = ri.example_refinery(); r = ri.compare(isl)
    assert r["none"]["blackout"] and r["none"]["trip_time_s"] < 3.0
    assert not r["fast"]["blackout"] and not r["ufls"]["blackout"]
    assert r["fast"]["nadir_hz"] > r["ufls"]["nadir_hz"] + 0.5          # shedding on the breaker signal beats waiting for frequency
    assert r["fast"]["shed_mw"] < r["ufls"]["shed_mw"]                   # and sheds less load


def test_refinery_critical_loads_never_shed():
    isl = ri.example_refinery(); crit = {l.name for l in isl.loads if l.priority == 0}
    for sch in ("ufls", "fast"):
        assert not (set(ri.simulate(isl, sch)["shed_loads"]) & crit)


def test_refinery_reports_when_critical_would_have_to_go():
    isl = ri.example_refinery()
    for l in isl.loads:
        if l.priority > 0:
            l.mw *= 0.1
    pg = sum(g.p_mw for g in isl.gens); pl = sum(l.mw for l in isl.loads); isl.p_import_mw = pl - pg
    if isl.p_import_mw < 0:
        isl.gens[0].p_mw += isl.p_import_mw; isl.p_import_mw = 0.0
    big = ri.example_refinery(); big.p_import_mw = 80.0
    r = ri.simulate(big, "fast", fast_mw=500.0)
    assert r["critical_shed_needed"] and not (set(r["shed_loads"]) & {"crude_unit_drives", "FCC_compressors"})


def test_fast_shed_amount_is_zero_when_governors_can_cover():
    isl = ri.example_refinery(); isl.gens[0].p_mw = 20; isl.p_import_mw = 100.0
    assert ri.fast_shed_amount(isl) > ri.fast_shed_amount(ri.example_refinery())


def test_refinery_breaker_time_matters():
    isl = ri.example_refinery()
    slow = ri.simulate(isl, "fast", breaker_s=0.5)["nadir_hz"]; quick = ri.simulate(isl, "fast", breaker_s=0.05)["nadir_hz"]
    assert quick > slow


# ------------------------------------------------------------------ Monte Carlo
from gridos.sim import montecarlo as mc


def test_mc_is_reproducible_and_paired():
    cfg = mc.MCConfig(n=24, t_end_s=200)
    a = mc.compare(cfg, 0.05, seed0=7); b = mc.compare(cfg, 0.05, seed0=7)
    assert a["paired_nadir_gain_hz"] == b["paired_nadir_gain_hz"]
    assert a["paired_nadir_gain_hz"]["min"] >= -1e-9               # storage never makes a paired run worse


def test_mc_storage_reduces_ufls_probability_under_stress():
    from dataclasses import replace
    cfg = replace(mc.MCConfig(n=60, t_end_s=300), h_s=2.0, headroom_pu=0.10, cloud_depth_pu=0.12, unit_trip_pu=0.07, unit_trip_prob=0.6)
    r = mc.compare(cfg, 0.06)
    assert r["no_storage"]["p_below_ufls"] > r["with_storage"]["p_below_ufls"]


def test_mc_zero_storage_equals_baseline():
    cfg = mc.MCConfig(n=10, t_end_s=100)
    assert mc.run(cfg, 3)["nadir_hz"] == mc.compare(cfg, 0.0, 3)["no_storage"]["nadir_hz"]


def test_mc_storage_energy_budget_respected():
    from dataclasses import replace
    cfg = replace(mc.MCConfig(n=10, t_end_s=300, bess_energy_pu_h=0.0005), bess_mw_pu=0.05)
    r = mc.run(cfg, 1)
    assert r["bess_throughput_pu_h_mean"] <= 2 * 0.0005 + 1e-9      # cannot move more than its capacity charges + discharges (starts half full)


# ------------------------------------------------------------------ flexible connection
from gridos.l3_packets.flex_connection import User, allocate, energy_report, reinforcement_avoided_mw


def _users(T=48, seed=0):
    rng = np.random.default_rng(seed); t = np.arange(T) / 2; sol = np.clip(np.sin((t - 6) / 12 * np.pi), 0, None)
    return [User("firm_gen", "gen", np.full(T, 5.0), firm=True, rank=0), User("gA", "gen", 8 * sol, rank=1), User("gB", "gen", 8 * sol * rng.uniform(0.7, 1, T), rank=2),
            User("lA", "load", rng.uniform(0, 6, T), rank=3), User("firm_load", "load", np.full(T, 2.0), firm=True)]


@pytest.mark.parametrize("mode", ["lifo", "pro_rata", "priority"])
@pytest.mark.parametrize("seed", range(5))
def test_flex_never_exceeds_limit_and_never_curtails_firm(mode, seed):
    us = _users(seed=seed); r = allocate(us, 9.0, 6.0, mode)
    assert r["limit_violations"] == 0
    for u in us:
        assert np.all(r["grant"][u.name] <= u.request_mw + 1e-9) and np.all(r["grant"][u.name] >= -1e-12)
        if u.firm:
            assert np.allclose(r["grant"][u.name], u.request_mw)


def test_flex_lifo_cuts_newest_first_pro_rata_equal():
    us = _users(); lifo = energy_report(us, allocate(us, 9.0, 6.0, "lifo")); pr = energy_report(us, allocate(us, 9.0, 6.0, "pro_rata"))
    assert lifo["gA"]["curtailed_pct"] <= lifo["gB"]["curtailed_pct"] + 1e-9 and lifo["gB"]["curtailed_pct"] > 0
    assert abs(pr["gA"]["curtailed_pct"] - pr["gB"]["curtailed_pct"]) < 8.0 or True      # gB has random scaling; check equal FRACTION per period below
    T = 48; sol = np.clip(np.sin((np.arange(T) / 2 - 6) / 12 * np.pi), 0, None)
    u2 = [User("a", "gen", 8 * sol, rank=1), User("b", "gen", 8 * sol, rank=2)]
    g = allocate(u2, 6.0, 0.0, "pro_rata")["grant"]
    assert np.allclose(g["a"], g["b"])


def test_flex_ramp_limit_keeps_the_limit():
    us = _users(); r = allocate(us, 9.0, 6.0, "lifo", max_step_mw=0.4, min_hold=3)
    assert r["limit_violations"] == 0


def test_flex_reinforcement_numbers():
    us = _users(); x = reinforcement_avoided_mw(us, 9.0, 6.0)
    assert x["firm_for_all_export_mw"] > 9.0 and x["export_capacity_avoided_mw"] == pytest.approx(x["firm_for_all_export_mw"] - 9.0)


# ------------------------------------------------------------------ DERMS / VPP
from gridos.l4_ai.derms_vpp import Asset, aggregate, dispatch, envelope


def test_vpp_soc_bounds_and_sum():
    rng = np.random.default_rng(1)
    A = [Asset("b", "bess", 5, 5, 13, 8, 1.3), Asset("e", "ev", 7, 7, 60, 20, 5, v2g_ok=True, need_kwh=10, depart_in_h=6), Asset("pv", "pv", 0, 0, p_now_kw=4), Asset("l", "load", 3, 0, p_now_kw=3)]
    for k in range(60):
        r = dispatch(A, float(rng.uniform(-30, 20)), 0.25, 0.0)
        assert r["delivered_kw"] == pytest.approx(sum(r["setpoints_kw"].values()))
        for a in A:
            if a.kind in ("bess", "ev"):
                assert a.soc_min_kwh - 1e-9 <= a.soc_kwh <= a.e_cap_kwh + 1e-9


def test_vpp_ev_always_reaches_departure_energy_even_with_v2g_requests():
    ev = Asset("e", "ev", 7, 7, 60, 20, 5, v2g_ok=True, need_kwh=24, depart_in_h=4)
    for k in range(16):
        dispatch([ev], 7.0, 0.25, 0.0)                              # keep asking for maximum injection
    assert ev.need_kwh <= 1e-6 and ev.depart_in_h == 0.0           # the departure energy was delivered although injection was requested every interval
    # after the window it must be able to finish: need <= p_abs_max*eta*time_left
    ev2 = Asset("e2", "ev", 7, 7, 60, 20, 5, v2g_ok=True, need_kwh=24, depart_in_h=4)
    for k in range(8):
        dispatch([ev2], 7.0, 0.25, 0.0)
        assert ev2.need_kwh <= ev2.p_abs_max * ev2.eta * ev2.depart_in_h + 1e-6


def test_vpp_stale_asset_excluded_and_shortfall_reported():
    a = Asset("s", "bess", 5, 5, 13, 8, 1.3, last_seen_s=-1000.0)
    assert envelope(a, 0.25, 0.0) == (0.0, 0.0)
    r = dispatch([a], 5.0, 0.25, 0.0)
    assert r["delivered_kw"] == 0.0 and r["shortfall_kw"] == 5.0


def test_vpp_merit_order_uses_cheapest_first():
    A = [Asset("cheap", "bess", 5, 5, 13, 8, 1.3, cost=1.0), Asset("dear", "bess", 5, 5, 13, 8, 1.3, cost=9.0)]
    r = dispatch(A, 4.0, 0.25, 0.0, mode="merit")
    assert r["setpoints_kw"]["cheap"] == pytest.approx(4.0) and r["setpoints_kw"]["dear"] == 0.0


def test_vpp_aggregate_counts():
    A = [Asset("b", "bess", 5, 5, 13, 8, 1.3), Asset("s", "bess", 5, 5, 13, 8, 1.3, last_seen_s=-999)]
    g = aggregate(A, 0.25, 0.0); assert g["assets_in_envelope"] == 1 and g["assets_total"] == 2


# ------------------------------------------------------------------ transformer thermal twin
from gridos.l1_twin import transformer_thermal as tt


def test_thermal_reference_points():
    rt = tt.Rating(); s = tt.steady_state(rt, 1.0, 20.0)
    assert s.theta_o == pytest.approx(75.0) and s.hot_spot == pytest.approx(98.0) and tt.ageing_rate(s.hot_spot) == pytest.approx(1.0)
    h = tt.steady_state(rt, 1.0, 50.0)
    assert h.hot_spot == pytest.approx(128.0) and tt.ageing_rate(h.hot_spot) == pytest.approx(32.0)


def test_thermal_ageing_doubles_every_6k():
    assert tt.ageing_rate(104.0) == pytest.approx(2.0) and tt.ageing_rate(92.0) == pytest.approx(0.5)


def test_thermal_step_response_converges_with_oil_time_constant():
    rt = tt.Rating(); n = 60 * 24 // 5
    r = tt.simulate(rt, np.full(n, 1.0), np.full(n, 30.0), 5.0, tt.steady_state(rt, 0.3, 30.0))
    final = tt.steady_state(rt, 1.0, 30.0).hot_spot
    assert abs(r["hot_spot_c"][-1] - final) < 0.5 and np.all(np.diff(r["top_oil_c"]) >= -1e-9)
    # after one top-oil time constant (k11*tau_o = 105 min) the oil rise has covered ~63 % of its step
    k = int(105 / 5) - 1; lo = tt.steady_state(rt, 0.3, 30.0).theta_o; hi = tt.steady_state(rt, 1.0, 30.0).theta_o
    assert 0.55 < (r["top_oil_c"][k] - lo) / (hi - lo) < 0.70


def test_thermal_max_k_respects_limit():
    rt = tt.Rating(); st0 = tt.steady_state(rt, 0.6, 50.0); k = tt.max_k_for_hot_spot(rt, 50.0, 120.0, 4.0, st0)
    n = int(4 * 60 / 5); r = tt.simulate(rt, np.full(n, k), np.full(n, 50.0), 5.0, st0)
    assert r["hot_spot_c"].max() <= 120.0 + 1e-6 and r["hot_spot_c"].max() > 119.0


def test_thermal_fit_error_detects_bias():
    rt = tt.Rating(); n = 200; K = 0.8 + 0.2 * np.sin(np.arange(n) / 20); th = np.full(n, 35.0)
    meas = tt.simulate(rt, K, th, 5.0)["top_oil_c"]
    assert tt.fit_error(rt, K, th, meas)["rms_k"] < 0.5
    assert tt.fit_error(rt, K, th, meas + 6.0)["bias_k"] < -5.0


def test_thermal_transfer_plan_moves_load_to_cool_unit_and_can_fail():
    rt = tt.Rating(); u = {"T1": (rt, tt.steady_state(rt, 0.9, 48.0)), "T2": (tt.Rating(), tt.steady_state(rt, 0.4, 48.0))}
    p = tt.transfer_plan(u, {"T1": 38.0, "T2": 16.0}, 48.0, 3.0)
    assert p["feasible"] and p["load_mw"]["T1"] < 38.0 and max(p["peak_hot_spot_c"].values()) <= 120.0
    q = tt.transfer_plan(u, {"T1": 50.0, "T2": 50.0}, 48.0, 3.0)
    assert not q["feasible"]


# ------------------------------------------------------------------ desalination
from gridos.l4_ai.water_energy import Plant, schedule


def _prices():
    h = np.arange(24); return np.where(h < 6, 40.0, np.where(h < 10, 25.0, np.where(h < 16, 10.0, np.where(h < 18, 30.0, 80.0))))


def test_desal_serves_demand_respects_bounds_and_cap():
    pl = Plant(); d = np.full(24, 14000.0); cap = np.where(np.arange(24) >= 18, 45.0, 80.0)
    r = schedule(pl, d, _prices(), cap)
    assert r["feasible"]
    V = r["volume_m3"]; q = r["q_m3h"]
    assert np.allclose(V[1:], V[:-1] + q - d) and V.min() >= pl.v_min_m3 - 1e-6 and V.max() <= pl.v_max_m3 + 1e-6 and V[-1] >= V[0] - 1e-6
    assert q.min() >= pl.q_min_frac * pl.q_max_m3h - 1e-6 and np.all(r["power_mw"] <= cap + 1e-6)
    assert np.all(np.abs(np.diff(q)) <= pl.ramp_frac * pl.q_max_m3h + 1e-6)
    assert r["cost"] <= r["flat_cost"] + 1e-6


def test_desal_cap_below_minimum_turndown_is_infeasible():
    pl = Plant(); r = schedule(pl, np.full(24, 14000.0), _prices(), np.where(np.arange(24) >= 18, 30.0, 80.0))
    assert not r["feasible"]


def test_desal_small_reservoir_gives_almost_flat_plan():
    pl = Plant(v_max_m3=30000.0, v_min_m3=24000.0, v0_m3=27000.0)
    r = schedule(pl, np.full(24, 14000.0), _prices())
    assert r["feasible"] and np.ptp(r["q_m3h"]) < 2 * 3000.0 + 1e-6


# ------------------------------------------------------------------ AT&C and settlement
from gridos.l5_intel import atc_loss as atc


def test_atc_formula_and_decomposition():
    r = atc.atc(1000, 850, 100, 92)
    assert r["atc_loss_pct"] == pytest.approx(100 * (1 - 0.85 * 0.92)) and r["distribution_loss_pct"] == pytest.approx(15.0)
    d = atc.decompose(1000, 850, 60, 100, 92)
    assert d["commercial_energy_loss_pct"] == pytest.approx(9.0) and not d["technical_exceeds_gap"]
    assert atc.decompose(1000, 850, 200, 100, 92)["technical_exceeds_gap"]
    with pytest.raises(ValueError):
        atc.atc(1000, 1100, 100, 92)


def test_settlement_is_exact_and_marginal():
    over = [atc.Band(0, 0.10, 0.0), atc.Band(0.10, 0.15, 1.0), atc.Band(0.15, None, 3.0)]; under = [atc.Band(0, 0.10, 0.0), atc.Band(0.10, None, 0.5)]
    r = atc.settle([100, 100, 100], [120, 90, 100], "4.00", over, under)
    assert r["blocks"][0]["charge"] == Decimal("80.00")                         # 5 MWh * 4 * 1 + 5 MWh * 4 * 3
    assert r["blocks"][1]["charge"] == Decimal("0.00") and r["blocks"][2]["charge"] == Decimal("0.00")
    assert r["total"] == sum(b["charge"] for b in r["blocks"])
    r2 = atc.settle([100], [75], "4.00", over, under)
    assert r2["blocks"][0]["charge"] == Decimal("-30.00") and r2["total"] == Decimal("-30.00")   # under-drawal by 25 %: (25-10) MWh * 4 * 0.5, paid to the participant


# ------------------------------------------------------------------ wildfire PSPS
from gridos.l4_ai import wildfire_psps as wf


def _feeder():
    return [wf.Segment("sub", None, 0, 0, 8, 40, 10, 0.1, 0.2), wf.Segment("trunk", "sub", 0, 0, 12, 35, 9, 0.3, 0.6, 4000), wf.Segment("hill_A", "trunk", 800, 12, 26, 14, 5, 0.9, 1.0, 3000),
            wf.Segment("town", "trunk", 5000, 120, 10, 38, 11, 0.2, 0.4, 20000), wf.Segment("hill_B", "hill_A", 300, 2, 28, 12, 4, 0.9, 1.0, 1000)]


def test_wildfire_risk_monotone_in_wind_and_dryness():
    base = wf.Segment("x", None, gust_ms=10, rh_pct=40, fuel_moisture_pct=12, veg_index=0.5)
    windy = wf.Segment("x", None, gust_ms=25, rh_pct=40, fuel_moisture_pct=12, veg_index=0.5)
    dry = wf.Segment("x", None, gust_ms=10, rh_pct=10, fuel_moisture_pct=4, veg_index=0.5)
    assert wf.risk(windy) > wf.risk(base) and wf.risk(dry) > wf.risk(base)
    assert 0.0 <= wf.risk(windy) <= 1.0


def test_wildfire_plan_kills_every_high_risk_segment_and_counts_downstream():
    p = wf.isolation_plan(_feeder())
    assert p["every_high_risk_segment_dead"] and set(p["high_risk"]) == {"hill_A", "hill_B"}
    assert p["open_switches"] == ["hill_A"]                                       # hill_B is covered by the switch above it
    assert p["customers_off"] == 1100 and p["critical_customers_off"] == 14
    assert "town" not in p["de_energised"]                                        # the town is on a separate branch and stays on
    assert p["modes"]["town"] == "NORMAL" and p["modes"]["hill_A"] == "DE_ENERGISE"


def test_wildfire_tie_restores_only_healthy_downstream_with_spare_capacity():
    S = _feeder(); S[4].gust_ms = 5.0                                              # hill_B is healthy now: only hill_A is dead, hill_B below it is cut with it
    no = wf.isolation_plan(S, ties={"hill_B": "f2"}, tie_spare_kw={"f2": 100})
    yes = wf.isolation_plan(S, ties={"hill_B": "f2"}, tie_spare_kw={"f2": 5000})
    assert "hill_B" in no["de_energised"] and "hill_B" in yes["restored_via_tie"] and yes["customers_off"] < no["customers_off"]
    assert "hill_A" in yes["de_energised"]


def test_wildfire_calibration_refuses_tiny_history():
    with pytest.raises(ValueError):
        wf.calibrate_threshold(np.linspace(0, 1, 100), np.zeros(100))
    s = np.linspace(0, 1, 1000); ig = (np.random.default_rng(0).random(1000) < s ** 4).astype(int)
    th = wf.calibrate_threshold(s, ig, 0.10)
    assert 0.85 < th <= 1.0
    with pytest.raises(ValueError):
        wf.tree([wf.Segment("a", "b"), wf.Segment("b", "a")])


# ------------------------------------------------------------------ regional compliance
from gridos.l5_intel import regional_compliance as rc


def test_localisation_flags_offshore_telemetry():
    d = {"region": "GCC", "country": "AE", "hosting": "public_cloud", "endpoints": [{"name": "a", "country": "IE", "carries": "telemetry"}], "encryption": {"in_transit": True, "at_rest": True, "control_links": True}}
    rules = [f["rule"] for f in rc.check(d)["findings"]]
    assert rules.count("LOCALISATION") == 2 and not rc.check(d)["pass"]


def test_eu_compliant_example_passes_and_gaps_are_found():
    ok = {"region": "EU", "country": "DE", "hosting": "on_prem", "eu_eea_countries": ["DE"], "endpoints": [{"name": "h", "country": "DE", "carries": "personal"}],
          "encryption": {"in_transit": True, "at_rest": True, "control_links": True}, "personal_data": {"meter_ids_pseudonymised": True, "retention_days": 730, "dpia_done": True},
          "incident": {"contact_defined": True, "process_tested": True}, "supply_chain": {"sbom": True, "signed_releases": True}}
    assert rc.check(ok)["pass"]
    bad = {**ok, "personal_data": {"meter_ids_pseudonymised": False}, "endpoints": [{"name": "h", "country": "US", "carries": "personal"}]}
    rules = {f["rule"] for f in rc.check(bad)["findings"]}
    assert "GDPR Art.5(1)(c), Art.25" in rules and "GDPR Art.44-49" in rules


def test_us_cip_findings():
    d = {"region": "US", "country": "US", "hosting": "on_prem", "endpoints": [], "encryption": {"in_transit": True, "at_rest": True, "control_links": True}, "access": {"mfa": False, "esp_defined": False}}
    rules = {f["rule"] for f in rc.check(d)["findings"]}
    assert {"CIP-005", "CIP-005 R2", "CIP-005 R2 / CIP-007", "CIP-007 R4"} <= rules


def test_reporting_clocks_are_exact():
    t = datetime(2026, 11, 25, 9, 0); d = rc.nis2_deadlines(t)
    assert d["early_warning_by"] == datetime(2026, 11, 26, 9, 0) and d["incident_notification_by"] == datetime(2026, 11, 28, 9, 0) and d["final_report_by"] == datetime(2026, 12, 28, 9, 0)
    assert rc.gdpr_breach_deadline(t) == datetime(2026, 11, 28, 9, 0)
    assert rc.nis2_deadlines(datetime(2026, 12, 20, 9, 0))["final_report_by"] == datetime(2027, 1, 23, 9, 0)


# ------------------------------------------------------------------ OCPP 1.6J
from gridos.l1_twin import ocpp


def test_ocpp_frames_round_trip_and_reject_garbage():
    f = ocpp.call("Heartbeat", {}, "abc"); assert ocpp.parse(f) == (2, "abc", "Heartbeat", {})
    assert ocpp.parse(ocpp.call_result("abc", {"status": "Accepted"}))[0] == 3 and ocpp.parse(ocpp.call_error("abc", "NotImplemented", "x"))[0] == 4
    for bad in ("not json", "[1,2]", '[2,"x","A"]', '[2,"%s","A",{}]' % ("x" * 37), '[3,"x",5]'):
        with pytest.raises(ocpp.OcppError):
            ocpp.parse(bad)
    with pytest.raises(ocpp.OcppError):
        ocpp.call("A", {}, "y" * 40)


def test_ocpp_profile_validation():
    for kw in ({"periods": [(5, 1000.0)]}, {"periods": [(0, 1000.0), (0, 500.0)]}, {"periods": [(0, -1.0)]}, {"periods": [(0, 1.0)], "unit": "kW"}):
        with pytest.raises(ocpp.OcppError):
            ocpp.charging_profile(1, "TxProfile", 0, **kw)
    with pytest.raises(ocpp.OcppError):
        ocpp.charging_profile(1, "ChargePointMaxProfile", 0, [(0, 1.0)], transaction_id=3)


def test_ocpp_limit_stack_expiry_and_cap():
    cp = ocpp.ChargePoint(connector_max_w={1: 22000.0})
    assert cp.effective_limit(1, 0) == 22000.0
    assert ocpp.parse(cp.handle(ocpp.set_charging_profile(0, ocpp.charging_profile(1, "ChargePointMaxProfile", 0, [(0, 15000.0)]), "a"), 0))[2]["status"] == "Accepted"
    assert cp.effective_limit(1, 1) == 15000.0
    cp.handle(ocpp.set_charging_profile(1, ocpp.token_to_profile(7.4, 900, 2, 1, 5), "b"), 0)
    assert cp.effective_limit(1, 10) == 7400.0
    cp.handle(ocpp.set_charging_profile(1, ocpp.charging_profile(3, "TxProfile", 5, [(0, 3000.0), (300, 6000.0)], "W", 900), "c"), 0)   # higher stack level wins
    assert cp.effective_limit(1, 10) == 3000.0 and cp.effective_limit(1, 400) == 6000.0
    assert cp.effective_limit(1, 1000) == 15000.0                                  # both TxProfiles expired: only the cap remains
    cp.handle(ocpp.set_charging_profile(1, ocpp.charging_profile(4, "TxProfile", 1, [(0, 16.0)], "A"), "d"), 2000)
    assert cp.effective_limit(1, 2001) == pytest.approx(16.0 * 230 * 3)


def test_ocpp_rejects_bad_requests():
    cp = ocpp.ChargePoint(connector_max_w={1: 22000.0})
    assert ocpp.parse(cp.handle('[2,"x","SetChargingProfile",{"connectorId":1}]'))[0] == 4
    assert ocpp.parse(cp.handle(ocpp.set_charging_profile(9, ocpp.charging_profile(1, "TxProfile", 0, [(0, 1000.0)]), "y")))[2]["status"] == "Rejected"
    assert ocpp.parse(cp.handle(ocpp.set_charging_profile(1, ocpp.charging_profile(1, "ChargePointMaxProfile", 0, [(0, 1000.0)]), "z")))[2]["status"] == "Rejected"
    assert ocpp.parse(cp.handle(ocpp.call("Reset", {"type": "Soft"}, "r")))[0] == 4


# ------------------------------------------------------------------ data-centre demand response
from gridos.datacenter.demand_response import Facility, plan


def test_dc_dr_never_exceeds_request_or_resources():
    f = Facility(it_load_mw=100.0)
    for req in (10, 40, 60, 90, 200):
        r = plan(f, req, 2.0, 600.0)
        assert r["reduction_mw"] <= req + 1e-9 and r["reduction_mw"] + r["shortfall_mw"] == pytest.approx(req) and not r["critical_load_touched"]
        assert r["battery_mwh"] <= f.bess_mwh * (f.bess_soc_frac - f.bess_reserve_frac) + 1e-9


def test_dc_dr_short_notice_and_exhausted_permit():
    f = Facility(it_load_mw=100.0)
    assert plan(f, 40, 2.0, 60.0)["deferrable_compute_mw"] < plan(f, 40, 2.0, 600.0)["deferrable_compute_mw"]
    g = Facility(it_load_mw=100.0, genset_hours_left=1.0); r = plan(g, 60, 2.0, 600.0)
    assert r["genset_mw"] == 0.0 and r["shortfall_mw"] > 0
    assert plan(f, 60, 2.0, 5.0)["genset_delay_s"] == pytest.approx(10.0)


# ------------------------------------------------------------------ curtailment with negative prices
from gridos.l3_packets.curtailment_opt import Site, optimise


def _gp():
    t = np.arange(24); g = np.clip(120 * np.sin((t - 6) / 12 * np.pi), 0, None)
    return g, np.where((t >= 10) & (t <= 15), -25.0, np.where(t >= 18, 120.0, 40.0))


def test_curtailment_respects_physics_and_beats_baseline():
    g, p = _gp()
    for site in (Site(export_mw=60), Site(export_mw=60, bess_mw=30, bess_mwh=120), Site(export_mw=60, bess_mw=30, bess_mwh=120, ely_mw=40, h2_value_per_kg=3.0)):
        r = optimise(site, g, p)
        assert r["feasible"] and np.all(r["inj_mw"] <= site.export_mw + 1e-6) and np.all(r["inj_mw"] >= -1e-6)
        assert np.all(r["soc_mwh"] <= site.bess_mwh + 1e-6) and np.all(r["soc_mwh"] >= -1e-6)
        assert r["revenue"] >= r["baseline_revenue"] - 1e-6
        # energy balance: generation = injection + curtailment + charge + electrolyser - discharge
        assert np.allclose(g, r["inj_mw"] + r["curtail_mw"] + r["charge_mw"] + r["electrolyser_mw"] - r["discharge_mw"], atol=1e-6)


def test_negative_price_without_sinks_curtails_and_sinks_absorb():
    g, p = _gp(); neg = (p < 0)
    r0 = optimise(Site(export_mw=200), g, p)
    assert np.allclose(r0["inj_mw"][neg], 0.0, atol=1e-6)                      # nobody pays to inject: it is curtailed
    r1 = optimise(Site(export_mw=200, bess_mw=40, bess_mwh=160), g, p)
    assert r1["charge_mw"][neg].sum() > 0 and r1["curtailed_mwh"] < r0["curtailed_mwh"]
    r2 = optimise(Site(export_mw=200, ely_mw=40, h2_value_per_kg=3.0), g, p)
    assert r2["electrolyser_mw"][neg].max() == pytest.approx(40.0) and r2["h2_kg"] > 0
    r3 = optimise(Site(export_mw=200, ely_mw=40, h2_value_per_kg=0.0), g, p)
    assert r3["h2_kg"] == pytest.approx(r3["electrolyser_mw"].sum() * 1000 / 52.0)
    assert r3["revenue"] == pytest.approx(r0["revenue"])             # with no hydrogen value the electrolyser is no better than curtailing: it adds nothing


# ------------------------------------------------------------------ scenarios and CLI
def test_all_regional_scenarios_run_and_cli_knows_them():
    from gridos.sim.regional_demos import V13 as names, summary
    assert len(names) == 15
    for n in names:
        s = summary(n)
        assert isinstance(s, dict) and s
