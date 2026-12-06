import json
import pathlib

import numpy as np
import pytest
from gridos.l1_twin import ne39
from gridos.l1_twin.powerflow import BR_B, BR_R, BR_X, RATE_A, RATE_B, PD, PG, PMAX, Network
from gridos.l3_packets import market
from gridos.l5_intel import real_data as R
from gridos.sim import long_timeline as L


@pytest.fixture(scope="module")
def net():
    return ne39.load()


def test_case_matches_the_stated_spec(net):
    kinds = ne39.branch_kinds()
    assert net.n == 39 and net.branch.shape[0] == 46 and kinds.count("line") == 34 and kinds.count("transformer") == 12
    assert net.gen.shape[0] == 10 and net.gen[:, PMAX].sum() == pytest.approx(6200.0) and net.gen[:, PMAX].min() == 250.0 and net.gen[:, PMAX].max() == 1000.0
    assert net.bus[:, PD].sum() == pytest.approx(5900.0)
    assert net.bus[38, 1] == 3 and net.gen[net.gen[:, PMAX] == 1000.0][0, 0] == 38                       # slack = bus 39 = the 1000 MW unit
    assert net.branch[0, [BR_R, BR_X, BR_B]] == pytest.approx([0.0035, 0.0411, 0.6987], rel=1e-9)         # trunk 1-2 as stated
    assert set(np.unique(net.branch[:, RATE_A])) <= {1200.0, 1400.0, 1600.0}
    assert np.allclose(net.branch[:, RATE_B], 1.15 * net.branch[:, RATE_A])
    assert sum(u.pmax for u in ne39.UNITS) == 6200.0 and [u.pmax for u in ne39.UNITS] == list(net.gen[:, PMAX])


def test_n1_is_secure_with_the_sized_ratings(net):
    r = ne39.n1_ac(net)
    assert r["cases"] == 46 and not r["violations"] and r["worst_loading_pct_of_rate_a"] < 70
    assert len(r["islanding"]) == 11                                                                  # radial branches: gen step-ups and two spurs, loss of a unit/bus, not a flow problem


def test_n2_has_only_marginal_overloads_and_no_emergency_rating_breach(net):
    r = ne39.n2_dc(net)
    assert r["pairs"] == 1035 and r["overload_rate_b"] == 0 and r["overload_rate_a"] <= 5 and r["worst_loading_pct_of_rate_a"] < 110


def test_real_ratings_let_the_secure_market_clear_where_derived_ratings_shed_load(net):
    c = market.default_costs(net)
    secure = market.clear(net, c, n1=True)
    assert float(secure.shed.sum()) == 0.0 and not len(secure.congested)
    derived = market.clear(net.with_derived_ratings(1.25), c, n1=True)
    assert float(derived.shed.sum()) > 1000.0                                                         # the v0.7 artefact: no N-1 headroom in the derived ratings


def test_largest_unit_loss_at_peak_exceeds_the_headroom(net):
    r = ne39.largest_unit_loss(net)
    assert not r["n1_reserve_adequate"] and r["shortfall_mw"] > 500 and r["reserve_needed_for_n1_mw"] == 1000.0


def test_frequency_response_headroom_decides_governor_lags_barely_matter():
    base = {h: ne39.frequency_response(headroom_frac=h) for h in (0.05, 0.10, 0.25)}
    assert base[0.05]["nadir_hz"] < base[0.10]["nadir_hz"] < base[0.25]["nadir_hz"] and base[0.25]["ufls_shed_mw"] == 0.0 and base[0.05]["ufls_shed_mw"] > 500
    sw = ne39.frequency_sweep(headroom_frac=0.10)
    nad = [v["nadir_hz"] for v in sw.values()]
    assert len(sw) == 15 and max(nad) - min(nad) < 0.05                                               # tau_g 0.05-0.25 s and tau_t 0-0.5 s: second-order next to headroom and ROCOF
    assert all(np.isfinite(n) for n in nad)
    assert base[0.05]["rocof_hz_s"] == pytest.approx(-1.01, abs=0.05)                                  # post-loss inertia: the lost 23.3 s unit takes its inertia with it (H 3.8 s left)


# ---- sourced data -----------------------------------------------------------------------------------------------------------
def test_every_fact_has_a_source_and_a_kind_and_the_json_is_in_sync():
    assert all(f.kind in ("published", "derived", "specified", "synthetic") for f in R.FACTS)
    assert all(f.url.startswith("http") for f in R.FACTS if f.kind == "published") and len({f.id for f in R.FACTS}) == len(R.FACTS)
    p = pathlib.Path(R.__file__).resolve().parents[1] / "data" / "real" / "provenance.json"
    on_disk = json.loads(p.read_text())
    assert [d["id"] for d in on_disk] == [f.id for f in R.FACTS]
    assert R.FACTS_BY_ID["in.nonsolar_ratio"].value == pytest.approx(247.21 / 260.45, abs=1e-3)


def test_profiles_reproduce_the_published_shape_anchors():
    h, y = R.day_profile("india", 5)
    assert abs(float(y[(h > 20)].max() / y.max()) - R.FACTS_BY_ID["in.nonsolar_ratio"].value) < 0.005 and 15.0 < h[np.argmax(y)] < 16.5
    hn, yn = R.day_profile("nepal", 7)
    assert 18 <= hn[np.argmax(yn)] <= 20
    assert R.SEASON["india"][0] == pytest.approx(R.FACTS_BY_ID["in.winter_ratio"].value, abs=1e-3)
    assert R.SEASON["nepal"][0] == pytest.approx(R.FACTS_BY_ID["np.dry_ratio"].value, abs=0.03)
    assert R.profile_summary("entsoe")["n_peaks"] == 2 and R.profile_summary("gcc")["n_peaks"] == 2
    assert R.SEASON["gcc"][6] == 1.0 and R.SEASON["gcc"][0] < 0.5


def test_year_profile_is_reproducible_and_csv_dropin_works(tmp_path):
    t1, y1 = R.year_profile("gcc", 1.0, 60, seed=3); t2, y2 = R.year_profile("gcc", 1.0, 60, seed=3)
    assert len(y1) == 8760 and np.allclose(y1, y2)
    f = tmp_path / "x.csv"; f.write_text("timestamp,demand_mw\n0,100\n1,120\n")
    t, v = R.load_csv_profile(str(f))
    assert list(v) == [100.0, 120.0]


def test_risk_score_validated_on_a_long_timeline():
    v = L.validate_risk_model(3.0, 1)
    assert v["hours"] == 26280 and v["n_outage_states"] > 30 and 0.05 < v["event_rate_test"] < 0.5
    assert v["refit_one_feature"]["mae"] < 0.5 * v["seven_point_calibration"]["mae"]                  # the 7-point calibration transfers badly (biased high)
    assert v["seven_point_calibration"]["auc"] > 0.95 and v["refit_one_feature"]["auc"] > 0.95        # but ranks the hours correctly
    assert v["two_feature_utilisation_and_n1_reserve"]["brier"] < 0.25 * v["brier_constant_event_rate"]


def test_restoration_time_scales_with_the_coal_ramp_rate_and_needs_headroom():
    t = {c: ne39.restoration_after_unit_loss(c, headroom_frac=0.25) for c in (0.5, 1.0, 2.0, 3.0)}
    mins = [t[c]["minutes"] for c in (0.5, 1.0, 2.0, 3.0)]
    assert all(t[c]["restored"] for c in t) and mins == sorted(mins, reverse=True) and mins[0] > 4 * mins[-1] * 0.9
    peak = ne39.restoration_after_unit_loss(1.0)                                                      # at the 5900 MW peak the survivors have only ~250 MW of headroom
    assert not peak["restored"] and peak["shortfall_mw"] == pytest.approx(700.0, abs=5.0)


def test_user_dynamics_set_is_applied(net):
    u = {x.bus: x for x in ne39.UNITS}
    thermal = [x.h for x in ne39.UNITS if x.bus != 39]
    assert u[39].h == 23.3 and all(4.0 <= h <= 5.0 for h in thermal) and abs(sum(thermal) / 9 - 4.5) < 1e-9
    assert all(0.01 <= x.d <= 0.05 and 6.0 <= x.td0p <= 8.0 for x in ne39.UNITS)
    m = ne39.machine_for_unit(39)
    assert (m.mp.h, m.mp.d, m.mp.td0p) == (23.3, 0.02, 7.0)


def test_trip_settings_50_and_60_hz_and_voltage_trips():
    t50, t60 = ne39.TripSettings.for_system(50), ne39.TripSettings.for_system(60)
    assert (t50.f_over, t50.f_under, t60.f_over, t60.f_under) == (50.5, 49.2, 60.5, 59.2) and t50.ufls_stages()[0][0] == 49.2 and t60.ufls_stages()[0][0] == 59.2
    t = np.arange(0, 5, 0.01)
    assert t50.voltage_trips(t, np.where((t > 1) & (t < 1.1), 1.2, 1.0)) == []                        # 100 ms overvoltage < 0.16 s: no trip
    assert t50.voltage_trips(t, np.where(t > 1, 1.2, 1.0))[0][1] == "OVER_VOLTAGE"
    assert t50.voltage_trips(t, np.where(t > 1, 0.8, 1.0))[0][0] == pytest.approx(3.0, abs=0.02)    # 2.0 s undervoltage delay
    assert t50.frequency_trips(t, np.where(t > 1, 50.6, 50.0))[0][1] == "OVER_FREQUENCY"
    assert ne39.frequency_response(headroom_frac=0.25, trips=t60)["nadir_hz"] > 59.5                  # the same system on a 60 Hz base
