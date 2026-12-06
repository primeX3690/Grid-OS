"""Round 11: CERC DSM tables, multi-machine refinery model, OCPP 2.0.1 / ISO 15118, reference data, loaders."""
import json
from datetime import date, datetime

import numpy as np
import pytest

from gridos import refdata
from gridos.l1_twin import iso15118 as iso, ocpp, ocpp201 as o2, transformer_thermal as tt
from gridos.l4_ai import refinery_dynamic as rd, refinery_islanding as ri, refinery_islanding_io as rio, wildfire_psps as wf
from gridos.l5_intel import cerc_dsm as dsm


# ------------------------------------------------------------------ CERC DSM
def test_normal_rate_is_highest_of_three():
    assert dsm.normal_rate(500, 450, 600) == 516.67            # (500+450+600)/3 beats both ACPs
    assert dsm.normal_rate(700, 450, 300) == 700.0 and dsm.normal_rate(300, 800, 100) == 800.0


def test_buyer_table_points_from_the_regulation():
    # tier 1, within band
    assert dsm.buyer_rate("under", 1, 50.00) == (pytest.approx(0.90), False) and dsm.buyer_rate("under", 1, 49.90)[0] == pytest.approx(1.00)
    assert dsm.buyer_rate("under", 1, 50.05)[0] == pytest.approx(0.50)
    assert dsm.buyer_rate("over", 1, 50.00)[0] == pytest.approx(1.0) and dsm.buyer_rate("over", 1, 50.05)[0] == pytest.approx(0.75) and dsm.buyer_rate("over", 1, 49.90)[0] == pytest.approx(1.5)
    # outside the band
    assert dsm.buyer_rate("under", 1, 50.07) == (0.0, False) and dsm.buyer_rate("under", 1, 50.12) == (0.10, True) and dsm.buyer_rate("under", 1, 49.85) == (1.0, False)
    assert dsm.buyer_rate("over", 1, 50.07)[0] == 0.5 and dsm.buyer_rate("over", 1, 50.12)[0] == 0.0 and dsm.buyer_rate("over", 1, 49.85)[0] == 1.5
    # tier 2 and 3
    assert dsm.buyer_rate("under", 2, 49.99)[0] == 0.8 and dsm.buyer_rate("under", 2, 50.03)[0] == 0.5
    assert dsm.buyer_rate("over", 2, 49.99)[0] == 1.5 and dsm.buyer_rate("over", 2, 50.03)[0] == 1.0 and dsm.buyer_rate("over", 2, 50.07)[0] == 0.75
    assert dsm.buyer_rate("over", 3, 49.99)[0] == 2.0 and dsm.buyer_rate("over", 3, 50.05)[0] == 1.0 and dsm.buyer_rate("over", 3, 50.10)[0] == 0.5
    with pytest.raises(ValueError):
        dsm.buyer_rate("sideways", 1, 50.0)


def test_buyer_limits_and_two_tier_buyer():
    assert dsm.buyer_limits(1000.0) == (100.0, 150.0) and dsm.buyer_limits(3000.0) == (100.0, 200.0)
    assert dsm.buyer_limits(200.0) == (40.0, None) and dsm.buyer_limits(900.0, "re_rich") == (200.0, 300.0) and dsm.buyer_limits(900.0, "super_re_rich") == (250.0, 350.0)


def test_buyer_charge_worked_example():
    r = dsm.buyer_charge(50.0, 57.5, 49.95, 500.0)             # schedule 200 MW, +30 MW; small buyer: first 40 MW all in VLB(1)
    assert r["payable_inr"] == pytest.approx(30 / 4 * 1000 * 5.0 * 1.25)
    big = dsm.buyer_charge(250.0, 280.0, 49.95, 500.0)         # schedule 1000 MW, +120 MW: 100 MW at 1.25, 20 MW at the VLB(2) over-drawal 1.5
    assert big["payable_inr"] == pytest.approx(100 / 4 * 1000 * 5 * 1.25 + 20 / 4 * 1000 * 5 * 1.5)
    under = dsm.buyer_charge(50.0, 45.0, 50.02, 500.0)
    assert under["payable_inr"] == pytest.approx(-(20 / 4 * 1000 * 5 * (0.90 - 0.08 * 2)))   # receivable


def test_general_seller_charges():
    assert dsm.general_seller_rate("under", True, 49.97) == (1.0, True) and dsm.general_seller_rate("under", True, 50.05)[0] == pytest.approx(0.85)
    assert dsm.general_seller_rate("under", True, 49.90)[0] == pytest.approx(1.5005, abs=1e-3) and dsm.general_seller_rate("over", True, 50.05)[0] == pytest.approx(0.5)
    assert dsm.general_seller_rate("under", False, 49.95) == (1.5, True) and dsm.general_seller_rate("under", False, 49.80)[0] == 2.0 and dsm.general_seller_rate("over", False, 50.00) == (0.0, False)
    r = dsm.general_seller_charge(25.0, 20.0, 49.93, 4.0)       # schedule 100 MW, -20 MW: 10 MW within limit, 10 MW beyond
    assert r["payable_inr"] == pytest.approx(2500 * 4 * (1 + 0.0715 * 4) + 2500 * 4 * 1.5)


def test_ws_seller_rules_and_x_factor_refusal():
    r = dsm.ws_seller_charge(10, 13, 40, 3.0, "solar", date(2026, 1, 10))
    assert r["payable_inr"] == pytest.approx(-9000.0)           # 3 MWh over within VLwS(1) of 4 MWh: receivable at contract rate
    r = dsm.ws_seller_charge(10, 20, 40, 3.0, "solar", date(2026, 1, 10))   # +10 MWh: 4 @100 %, 2 @90 %, 4 beyond @0
    assert r["payable_inr"] == pytest.approx(-(4000 * 3 + 2000 * 3 * 0.9))
    u = dsm.ws_seller_charge(10, 0, 40, 3.0, "wind", date(2026, 1, 10))   # -10 MWh: limits 6 and 8 MWh
    assert u["payable_inr"] == pytest.approx(6000 * 3 + 2000 * 3 * 1.1 + 2000 * 3 * 2.0)
    with pytest.raises(ValueError):
        dsm.ws_seller_charge(10, 13, 40, 3.0, "solar", date(2026, 11, 26))
    after = dsm.ws_seller_charge(10, 13, 40, 3.0, "solar", date(2026, 11, 26), x_pct=50.0)
    assert after["limits_mwh"] == pytest.approx((0.05 * 25, 0.10 * 25))   # base = 50 % of 40 + 50 % of 10 = 25
    assert dsm.ws_limits_pct("wind", date(2026, 3, 31)) == (15.0, 20.0) and dsm.ws_limits_pct("wind", date(2026, 4, 1)) == (10.0, 15.0)


# ------------------------------------------------------------------ multi-machine refinery
def test_dynamic_initial_state_is_an_equilibrium():
    isl = ri.example_refinery(); st = rd.initial_state(isl); net = rd.Net(); b = rd._b(isl, net); bt = 1 / net.x_tie_pu
    th = rd._theta(b, st["delta"], bt, st["p_load_pu"], True)
    assert th == pytest.approx(st["theta"])
    pe = b * np.sin(st["delta"] - th)
    assert np.allclose(pe, st["pm_pu"])
    assert -bt * np.sin(th) * isl.s_base == pytest.approx(isl.p_import_mw)


def test_dynamic_agrees_with_single_machine_and_orders_schemes():
    isl = ri.example_refinery()
    none = rd.simulate(isl, "none"); fast = rd.simulate(isl, "fast"); roc = rd.simulate(isl, "rocof")
    assert none["blackout"] and 1.0 < none["trip_time_s"] < 3.0
    assert not fast["blackout"] and not roc["blackout"]
    single = ri.simulate(isl, "fast")["nadir_hz"]
    assert abs(fast["nadir_hz"] - single) < 0.25               # same physics: the two models agree on the nadir within a quarter hertz
    assert fast["nadir_hz"] > 49.0 and fast["shed_mw"] < 62.0
    crit = {l.name for l in isl.loads if l.priority == 0}
    assert not (set(fast["shed_loads"]) | set(roc["shed_loads"])) & crit
    assert fast["final_angle_spread_deg"] < 20.0                # machines stay in step


def test_rocof_estimate_is_close_to_the_true_deficit():
    isl = ri.example_refinery(); r = rd.simulate(isl, "rocof")
    assert r["rocof_estimated_deficit_mw"] == pytest.approx(isl.p_import_mw, rel=0.15)


def test_dynamic_loss_of_synchronism_is_reported():
    isl = ri.example_refinery()
    with pytest.raises(ValueError):                           # machines so weak that the pre-event point is already beyond the transfer limit
        rd.simulate(isl, "none", net=rd.Net(xd_pu=1.4, xstep_pu=0.1))
    r = rd.simulate(isl, "fast", net=rd.Net(xd_pu=0.9, xstep_pu=0.1))   # fine with the tie, no equilibrium once islanded: reported, not hidden
    assert r["blackout"] and r["collapse_time_s"] is not None and "LOSS_OF_SYNCHRONISM" in [e[1] for e in r["events"]]


def test_contingency_table_monotone_and_covers_import():
    isl = ri.example_refinery(); t = rd.contingency_table(isl, [0, 20, 40, 60, 80, 100])
    need = [x["required_mw"] for x in t]
    assert need == sorted(need) and t[0]["required_mw"] == 0.0
    assert all(x["covered"] for x in t[:5])


def test_site_loader_round_trip_and_refusals(tmp_path):
    g = tmp_path / "g.csv"; l = tmp_path / "l.csv"
    g.write_text("name,p_mw,p_max_mw,h_s,droop,tau_g_s\nGT1,40,50,4.5,0.04,0.5\nST1,25,35,3.5,0.05,1.5\n")
    l.write_text("name,mw,priority\ncrude,60,0\ncooling,30,1\noffsites,15,3\n")
    isl = rio.load_site(str(g), str(l)); assert isl.p_import_mw == pytest.approx(40.0) and len(isl.gens) == 2
    l.write_text("name,mw,priority\ncrude,20,0\n")
    with pytest.raises(ValueError):
        rio.load_site(str(g), str(l))                          # exports
    l.write_text("name,mw,priority\ncrude,abc,0\n")
    with pytest.raises(ValueError):
        rio.load_site(str(g), str(l))


# ------------------------------------------------------------------ OCPP 2.0.1
NOW = datetime(2026, 11, 26, 18, 0)


def _station():
    st = o2.ChargingStation(evse_max_w={1: 22000.0, 2: 11000.0}); st.transactions[1] = "tx-1"; return st


def test_ocpp201_profile_rules():
    st = _station(); good_max = o2.charging_profile(1, "ChargingStationMaxProfile", 0, "Absolute", [(0, 15000.0)], start=NOW)
    ans = lambda f: ocpp.parse(st.handle(f, NOW))[2]
    assert ans(o2.set_charging_profile(0, good_max, "a"))["status"] == "Accepted"
    assert ans(o2.set_charging_profile(1, good_max, "b"))["statusInfo"]["reasonCode"] == "InvalidValue"                # max profile belongs to evse 0
    rel = o2.charging_profile(2, "ChargingStationMaxProfile", 0, "Relative", [(0, 1.0)])
    assert ans(o2.set_charging_profile(0, rel, "c"))["status"] == "Rejected"
    assert ans(o2.set_charging_profile(1, o2.charging_profile(3, "TxProfile", 1, "Relative", [(0, 7400.0)]), "d"))["statusInfo"]["reasonCode"] == "MissingParam"
    assert ans(o2.set_charging_profile(1, o2.charging_profile(4, "TxProfile", 1, "Relative", [(0, 7400.0)], transaction_id="other"), "e"))["statusInfo"]["reasonCode"] == "TxNotFound"
    assert ans(o2.set_charging_profile(1, o2.charging_profile(5, "TxProfile", 1, "Relative", [(0, 7400.0)], transaction_id="tx-1"), "f"))["status"] == "Accepted"
    assert ans(o2.set_charging_profile(9, o2.charging_profile(6, "TxDefaultProfile", 0, "Relative", [(0, 7400.0)]), "g"))["statusInfo"]["reasonCode"] == "UnknownEVSE"
    absent = o2.charging_profile(7, "TxDefaultProfile", 0, "Absolute", [(0, 7400.0)])                                    # Absolute without startSchedule
    assert ans(o2.set_charging_profile(2, absent, "h"))["statusInfo"]["reasonCode"] == "InvalidSchedule"
    bad = o2.charging_profile(8, "TxDefaultProfile", 0, "Recurring", [(0, 7400.0)], start=NOW)
    assert ans(o2.set_charging_profile(2, bad, "i"))["statusInfo"]["reasonCode"] == "InvalidValue"
    assert ocpp.parse(st.handle('[2,"x","SetChargingProfile",{"evseId":1}]', NOW))[0] == 4


def test_ocpp201_composite_is_minimum_with_stack_and_expiry():
    st = _station()
    st.handle(o2.set_charging_profile(0, o2.charging_profile(1, "ChargingStationMaxProfile", 0, "Absolute", [(0, 15000.0), (1800, 9000.0)], start=NOW), "a"), NOW)
    st.handle(o2.set_charging_profile(1, o2.charging_profile(2, "TxProfile", 1, "Relative", [(0, 7400.0)], transaction_id="tx-1", duration_s=2400), "b"), NOW)
    c = st.composite_schedule(1, NOW, 3600)
    assert [(p["startPeriod"], p["limit"]) for p in c["chargingSchedulePeriod"]] == [(0, 7400.0), (2400, 9000.0)]
    assert st.limit_w(2, NOW) == 11000.0 or st.limit_w(2, NOW) == 11000                                               # evse 2 limited by hardware (11 kW < 15 kW cap)
    amp = st.composite_schedule(1, NOW, 600, "A")["chargingSchedulePeriod"][0]["limit"]
    assert amp == pytest.approx(7400.0 / (230 * 3), abs=1e-3)


def test_ocpp201_ev_needs_validation():
    st = _station()
    ok = {"evseId": 1, "chargingNeeds": {"requestedEnergyTransfer": "AC_three_phase", "acChargingParameters": {"energyAmount": 20000, "evMinCurrent": 6, "evMaxCurrent": 32, "evMaxVoltage": 400}}}
    assert st.notify_needs(ok)["status"] == "Accepted"
    bad = json.loads(json.dumps(ok)); bad["chargingNeeds"]["acChargingParameters"]["evMaxCurrent"] = 3
    assert st.notify_needs(bad)["status"] == "Rejected" and st.notify_needs({"evseId": 1})["status"] == "Rejected"


# ------------------------------------------------------------------ ISO 15118
def test_iso15118_plan_respects_pmax_and_reports_shortfall():
    sch = [iso.PMaxEntry(0, 3600, 3000.0), iso.PMaxEntry(3600, 3600, 11000.0)]
    tariff = np.array([5, 5, 5, 5, 1, 1, 1, 1], float)
    plan = iso.ev_plan(sch, 8.0, 7200, 11000.0, tariff, 900)
    assert plan["shortfall_kwh"] == pytest.approx(0.0) and iso.validate_profile(plan["profile"], sch, 900)[0]
    assert all(e["max_power_w"] <= 3000.0 + 1e-6 for e in plan["profile"] if e["start_s"] < 3600) and sum(e["max_power_w"] for e in plan["profile"] if e["start_s"] < 3600) == pytest.approx(0.0)   # cheap period is later
    big = iso.ev_plan(sch, 40.0, 7200, 11000.0, tariff, 900)
    assert big["shortfall_kwh"] > 0 and big["delivered_kwh"] + big["shortfall_kwh"] == pytest.approx(40.0)
    over = [{"start_s": 0, "max_power_w": 5000.0}]
    assert not iso.validate_profile(over, sch, 900)[0]
    assert not iso.validate_profile([{"start_s": 9000, "max_power_w": 100.0}], sch, 900)[0]


def test_iso15118_from_ocpp_composite_and_sequence():
    st = _station()
    st.handle(o2.set_charging_profile(0, o2.charging_profile(1, "ChargingStationMaxProfile", 0, "Absolute", [(0, 6000.0), (1800, 12000.0)], start=NOW), "a"), NOW)
    sch = iso.pmax_schedule_from_ocpp201(st.composite_schedule(1, NOW, 3600))
    assert [(e.start_s, e.duration_s, e.p_max_w) for e in sch] == [(0, 1800, 6000.0), (1800, 1800, 12000.0)]
    c = iso.SequenceChecker()
    for m, s in [("SessionSetup", None), ("ServiceDiscovery", None), ("PaymentServiceSelection", None), ("Authorization", None), ("ChargeParameterDiscovery", None), ("PowerDelivery", True),
                 ("ChargingStatus", None), ("ChargingStatus", None), ("PowerDelivery", False), ("SessionStop", None)]:
        c.feed(m, s)
    assert c.done
    bad = iso.SequenceChecker(); bad.feed("SessionSetup")
    with pytest.raises(ValueError):
        bad.feed("PowerDelivery", True)
    with pytest.raises(ValueError):
        iso.SequenceChecker().feed("ChargingStatus")


# ------------------------------------------------------------------ transformer preset, reference data, wildfire loader
def test_annex_e_preset_reference_point():
    r = tt.annex_e_onan_gt1mva(); s = tt.steady_state(r, 1.0, 20.0)
    assert s.hot_spot == pytest.approx(98.0) and (r.x, r.y, r.R, r.tau_o_min, r.tau_w_min) == (0.8, 1.3, 6.0, 210.0, 10.0)


def test_reference_files_carry_sources_and_h2_value_needs_a_netback():
    for n in ("in_h2_prices", "cerc_dsm_2024", "wildfire_anchors", "refinery_islanding_refs"):
        d = refdata.load(n); assert d["as_of"] and (d.get("sources") or d.get("anchors") or d.get("practice"))
    assert refdata.h2_value_inr_per_kg("refinery_lowest", 0.5) == pytest.approx(139.5)
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError):
            refdata.h2_value_inr_per_kg("refinery_lowest", bad)
    with pytest.raises(ValueError):
        refdata.h2_value_inr_per_kg("spot", 0.5)
    assert refdata.load("cerc_dsm_2024")["amendments_read"][0]["in_force"] == "2024-12-23"


def test_wildfire_csv_loader_and_calibration(tmp_path):
    rng = np.random.default_rng(3); rows = ["segment,ts,ignition,gust_ms,rh_pct,fuel_moisture_pct,veg_index,exposure"]
    for i in range(1500):
        g = rng.uniform(2, 30); rh = rng.uniform(8, 70); fm = rng.uniform(3, 18); veg = rng.uniform(0, 1); ex = rng.uniform(0.2, 1)
        s = wf.risk(wf.Segment("x", None, gust_ms=g, rh_pct=rh, fuel_moisture_pct=fm, veg_index=veg, exposure=ex))
        ign = int(rng.random() < s ** 3 * 0.8)
        rows.append(f"s{i % 40},{i},{ign},{g:.2f},{rh:.1f},{fm:.1f},{veg:.2f},{ex:.2f}")
    f = tmp_path / "h.csv"; f.write_text("\n".join(rows))
    sc, ig = wf.load_ignition_csv(str(f)); assert len(sc) == 1500 and ig.sum() >= 5
    th = wf.calibrate_threshold(sc, ig, 0.10); assert 0.0 < th <= 1.0 and float(np.mean(sc >= th)) <= 0.10
    f.write_text("segment,ts\ns,1\n")
    with pytest.raises(ValueError):
        wf.load_ignition_csv(str(f))
    f.write_text("segment,ts,ignition,gust_ms,rh_pct,fuel_moisture_pct,veg_index,exposure\ns,1,0,,50,10,0.5,1\n")
    with pytest.raises(ValueError):
        wf.load_ignition_csv(str(f))


def test_new_scenarios_run():
    from gridos.sim.regional_demos import V13, summary
    assert {"cerc-dsm", "refinery-dynamic", "ocpp201-iso15118"} <= set(V13)
    for n in ("cerc-dsm", "refinery-dynamic", "ocpp201-iso15118"):
        assert summary(n)
