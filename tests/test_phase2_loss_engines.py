"""The five grid-loss engines: congestion (DLR), curtailment/forecast, theft/AT&C, transformer failure, voltage/VAR."""
import math

import numpy as np
import pytest

from gridos.l1_twin import dlr, dlr_realtime as R, dlms_tamper as TM, transformer_c5791 as T
from gridos.l4_ai import bess_h2_cooptimizer as CO, vvo_cvr as V
from gridos.l5_intel import dtr_audit as DA, forecast_prob as FP


# ------------------------------------------------------------------ 1. DLR
def test_wind_angle_and_cooling_monotonic():
    assert R.wind_angle_to_conductor(90, 0) == 90 and R.wind_angle_to_conductor(180, 0) == 0 and R.wind_angle_to_conductor(350, 0) == 10
    sp = R.Span("a", 0.0)
    cross = R.ampacity_ieee738(sp.conductor, R.Weather(30, 2.0, 90, 900), 0.0)
    para = R.ampacity_ieee738(sp.conductor, R.Weather(30, 2.0, 0, 900), 0.0)
    assert cross > para > 0                                       # perpendicular wind cools more
    assert R.ampacity_ieee738(sp.conductor, R.Weather(30, 2.0, 90, 900), 0.0) > R.ampacity_ieee738(sp.conductor, R.Weather(45, 2.0, 90, 900), 0.0)


def test_ieee738_and_cigre_agree_within_engineering_tolerance():
    c = dlr.Conductor()
    for w in (R.Weather(30, 2.0, 90, 900), R.Weather(40, 1.0, 45, 1000), R.Weather(25, 4.0, 90, 600)):
        a, b = R.ampacity_ieee738(c, w, 0.0), R.ampacity_cigre(c, w, 0.0)
        assert abs(a - b) / a < 0.12                              # the two methods differ by a few % in the literature


def test_sag_grows_with_temperature_and_limits_ampacity():
    sp = R.Span("tight", 0.0, attach_h_m=14.0, sag_ref_m=5.0, min_clearance_m=7.0)
    assert R.sag_at(sp, 100) > R.sag_at(sp, 15) and R.sag_at(sp, 15) == pytest.approx(5.0, abs=1e-6)
    r = R.rate_span(sp, [R.Weather(30, 2.0, 90, 900)], 600.0)
    assert r.limiting == "clearance" and r.ampacity_a < r.thermal_a
    assert R.clearance_at(sp, R.clearance_limit_temp(sp)) == pytest.approx(7.0, abs=1e-3)


def test_fusion_is_conservative_and_alerts_rank():
    sp = R.Span("s", 0.0)
    w = R.fuse_weather([R.Weather(30, 3.0, 90, 800, 1.0, 0.2), R.Weather(30, 0.5, 0, 800, 1.0, 0.5)], sp)
    assert 0.6 <= w.wind_ms < 1.75 and R.wind_angle_to_conductor(w.wind_from_deg, 0.0) == 0.0     # disagreement -> worst-case angle
    assert R.fuse_weather([], sp).quality == 0.0 and R.fuse_weather([], sp).wind_ms == 0.6
    hi = R.rate_span(sp, [R.Weather(30, 0.6, 0, 1000)], 1100.0)
    lo = R.rate_span(sp, [R.Weather(20, 4.0, 90, 200)], 500.0)
    assert hi.level in ("ALARM", "TRIP_RISK") and hi.time_to_limit_s is not None and lo.level == "OK" and lo.gain_pct > 0
    al = R.congestion_alerts([lo, hi], 90.0)
    assert al and al[0]["span"] == hi.span and len(al) == 1


def test_extreme_heat_derating_mena():
    d = R.extreme_heat_derate(dlr.Conductor(), 55.0, 1100.0)
    assert d["hot_a"] < d["design_a"] and 5 < d["derate_pct"] < 40


# ------------------------------------------------------------------ 2. forecasting + co-optimiser
def _pv_series(days=60, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 96
    hod = (np.arange(n) % 96) / 4.0
    clear = np.clip(np.sin(np.pi * (hod - 6) / 12), 0, None)
    cloud = np.clip(0.75 + 0.2 * np.sin(np.arange(n) / 700.0) + rng.normal(0, 0.12, n), 0.1, 1.0)
    return 50 * clear * cloud, hod, 50 * clear


def test_quantile_forecast_calibrated_and_ordered():
    y, hod, exo = _pv_series()
    fc = FP.ProbForecaster(horizons_min=(15, 360, 2880), max_iter=40).fit(y[:48 * 96], hod[:48 * 96], exo[:48 * 96])
    res = FP.evaluate(fc, y, hod, exo, slice(48 * 96, 59 * 96))
    for h, m in res.items():
        assert 0.6 <= m["coverage_80"] <= 0.97, (h, m)
    t = np.arange(50 * 96, 50 * 96 + 200)
    p = fc.predict(y, t, hod, exo, 360, floor=0.0)
    assert np.all(p["p10"] <= p["p50"] + 1e-9) and np.all(p["p50"] <= p["p90"] + 1e-9) and p["p10"].min() >= 0
    assert FP.pinball(np.array([1.0]), np.array([0.0]), 0.9) == pytest.approx(0.9)


def test_dust_front_ramp_nowcast():
    g = np.clip(1000 * np.sin(np.pi * (np.arange(96) / 4 - 6) / 12), 0, None)
    r = FP.dust_front_ramp(g, 15, front_distance_km=40, front_speed_ms=12, aod_peak=2.5, now_idx=40)
    assert 50 < r["arrival_min"] < 60 and r["min_multiplier"] < 0.5 and np.all(r["ghi"] <= g + 1e-9)
    assert FP.dust_front_ramp(g, 15, 40, 12, 0.0)["min_multiplier"] == 1.0


def test_bess_h2_cooptimiser_beats_no_flex_and_handles_negative_prices():
    h = np.arange(96) / 4
    pv = np.clip(40 * np.sin(np.pi * (h - 6) / 12), 0, None)
    scen = np.vstack([pv * 0.7, pv, pv * 1.2])
    price = np.where((h > 11) & (h < 15), -5.0, 60.0)
    cap = np.full(96, 30.0)
    r, b = CO.cooptimise(scen, price, cap), CO.baseline_no_flex(scen, price, cap)
    assert r["cost"] < b["cost"] and r["expected_curtail_mwh"] < b["expected_curtail_mwh"] and r["h2_kg"] > 0
    neg = CO.negative_price_hours(price)
    mid = r["scen"][1]
    assert np.all(mid["x"][neg] <= 1e-6)                           # never exports into a negative price when sinks exist
    assert np.all(mid["soc"] <= CO.Bess().mwh + 1e-6) and np.all(r["schedule_mw"] <= cap + 1e-9)
    # congestion: a tight (DLR-limited) cap must still balance energy exactly
    r2 = CO.cooptimise(scen, price, np.full(96, 10.0))
    for sc in range(3):
        s = r2["scen"][sc]
        assert np.allclose(s["x"] + s["ch"] - s["dis"] + s["elz"] + s["cur"], scen[sc], atol=1e-6)


# ------------------------------------------------------------------ 3. theft / AT&C
def _dtr_case(seed=1, n=60, steps=96 * 7, thieves=(5, 17, 42), frac=0.6):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.05, 0.4, n)
    hod = (np.arange(steps) % 96) / 4
    shape = 1 + 0.5 * np.sin(2 * np.pi * (hod - 18) / 24)
    true = base * shape[:, None] * rng.uniform(0.85, 1.15, (steps, n))
    rep = true.copy()
    for t_ in thieves:
        rep[:, t_] *= (1 - frac)
    spec = DA.DtrSpec("DTR1")
    tech = DA.technical_loss_kwh(true.sum(axis=1) / 0.25, spec, 0.25)
    dtr = true.sum(axis=1) + tech
    return spec, dtr, rep, true, set(thieves)


def test_dtr_energy_balance_flags_theft_not_honest_dtr():
    spec, dtr, rep, true, thieves = _dtr_case()
    a = DA.audit(dtr, rep, spec)
    assert a["flagged"] and a["nontechnical_pct"] > 2 and 0 < a["technical_pct"] < 8
    clean = DA.audit(dtr, true, spec)
    assert not clean["flagged"] and clean["nontechnical_pct"] < 1.0


def test_theft_nodes_pinpointed_with_and_without_tamper_events():
    spec, dtr, rep, true, thieves = _dtr_case()
    a = DA.audit(dtr, rep, spec)
    top = {r["consumer"] for r in DA.pinpoint(a["residual_kwh"], rep, top_k=3)}
    assert len(top & thieves) >= 2
    ev = TM.parse_event_log("M5", [(100.0, 201), (101.0, 202), (500.0, 203), (900.0, 9999)])
    sc = TM.tamper_score(ev, now=1000.0)
    assert sc["counts"] == {"cover_open": 1, "magnetic": 1} and sc["score"] > 1.5 and ev[-1].category == "other"
    ts = np.zeros(60); ts[17] = 2.0
    top2 = [r["consumer"] for r in DA.pinpoint(a["residual_kwh"], rep, ts, top_k=3)]
    assert 17 in top2


def test_consumption_anomaly_scores_step_drop():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.2, 0.3, (200, 10)); X[100:, 4] *= 0.05
    s = DA.consumption_anomaly(X)
    assert int(np.argmax(s)) == 4 and s[4] > 2 * np.median(s)


# ------------------------------------------------------------------ 4. transformer: C57.91 + DGA + RUL
def test_c5791_rated_hotspot_and_ageing_reference():
    p = T.C5791()
    assert T.hot_spot(T.steady(p, 1.0), 30.0) == pytest.approx(110.0)          # 30 + 55 + 25
    assert T.faa(110.0) == pytest.approx(1.0) and T.faa(120.0) > 2.5 and T.faa(98.0) < 0.35
    sim = T.simulate(p, [1.5] * 24, [30.0] * 24, 0.25, T.steady(p, 0.5))
    assert 30 < sim["hot_spot_c"][0] < sim["hot_spot_c"][-1] <= T.hot_spot(T.steady(p, 1.5), 30) + 1e-9      # exponential approach


def test_hot_climate_derating_and_relief():
    p = T.C5791()
    assert T.max_loading(p, 55.0) < T.max_loading(p, 30.0) < 1.15
    assert T.relief_mva(p, 10.0, 10.0, 55.0) > 1.0 and T.relief_mva(p, 10.0, 5.0, 30.0) == 0.0


def test_dga_classifiers_and_rul():
    assert T.duval_zone(98, 1, 1) == "PD" and T.duval_zone(100, 10, 2) == "T1" and T.duval_zone(60, 35, 2) == "T2"
    assert T.duval_zone(10, 80, 8) == "T3" and T.duval_zone(40, 20, 40) == "D1" and T.duval_zone(10, 30, 60) == "D2"
    assert T.rogers_ratio(h2=100, ch4=5, c2h6=50, c2h4=2, c2h2=1) == "PD"
    assert T.rogers_ratio(h2=100, ch4=20, c2h6=5, c2h4=10, c2h2=15) == "D1"
    assert T.rogers_ratio(h2=1, ch4=1, c2h6=1, c2h4=1, c2h2=1) == "UNDETERMINED"
    with pytest.raises(ValueError):
        T.duval_zone(0, 0, 0)
    p = T.C5791()
    healthy = T.remaining_useful_life(p, 20_000, 98.0)
    faulty = T.remaining_useful_life(p, 20_000, 98.0, "D2", 2.0)
    assert faulty["rul_years"] < 0.2 * healthy["rul_years"] and faulty["urgent"] and not healthy["urgent"]
    assert T.remaining_useful_life(p, 20_000, 120.0)["thermal_rul_years"] < healthy["thermal_rul_years"] / 3


# ------------------------------------------------------------------ 5. VVO / CVR
def test_sweep_conserves_power_and_is_unbalanced():
    fd = V.demo_feeder(14)
    r = V.solve(fd, 0, (0, 0), False)
    assert r["converged"] and r["loss_mw"] > 0
    mags = np.abs(r["V"][-1])
    assert mags.max() - mags.min() > 0.01                                          # genuinely unbalanced voltages
    pin, pload = r["head_mw"], r["load_mw"]
    assert pin == pytest.approx(pload + r["loss_mw"], rel=0.02)                     # P_in = P_load + I2R (load exponent applied on |V|)


def test_volt_var_curve_1547():
    assert V.volt_var_1547(0.90) == 0.44 and V.volt_var_1547(1.0) == 0 and V.volt_var_1547(1.10) == -0.44
    assert V.volt_var_1547(1.05) == pytest.approx(-0.44 * 0.03 / 0.06)


def test_vvo_fixes_violations_and_cvr_saves_energy():
    fd = V.demo_feeder(14, heavy=1.0)                                               # baseline violates 0.95 pu
    base = V.solve(fd, 0, (0, 0), False)
    o = V.optimise(fd)
    assert base["vmin"] < 0.95 and o["feasible"] and o["optimised"]["vmin"] >= 0.95 - 1e-9 and o["optimised"]["vmax"] <= 1.05 + 1e-9
    tap_only = min(V.solve(fd, t, (0, 0), False)["head_mw"] for t in range(-16, 17)
                   if V.solve(fd, t, (0, 0), False)["vmin"] >= 0.95)
    assert o["optimised"]["head_mw"] <= tap_only + 1e-9                             # capacitors/inverters beat a tap-only fix
    light = V.demo_feeder(14, heavy=0.45)                                           # in band at baseline -> CVR lowers demand
    o2 = V.optimise(light)
    assert o2["feasible"] and o2["demand_reduction_pct"] > 0.2 and 0.5 < o2["cvr_factor"] < 1.0
