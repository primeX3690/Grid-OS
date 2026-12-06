"""Design-note part 2, Layer 5: forecasting (weather + festivals), macro routing, policy sandbox, green audit, fleet updates."""
import datetime as dt
import os
import tempfile

import numpy as np

from gridos.common.types import GenKind
from gridos.l1_twin.powerflow import Network
from gridos.l5_intel.fleet import (ConfigBundle, EdgeUpdater, FleetAuthority, FleetOrchestrator, SafetyEnvelope, UpdateError)
from gridos.l5_intel.forecast_ext import (FestivalCalendar, RenewableForecast, clear_sky_ghi, evaluate_horizons, pv_power, wind_power)
from gridos.l5_intel.green_audit import GreenAccount
from gridos.l5_intel.macro_alloc import Interconnector, MacroRegion, demo_system, plan_macro
from gridos.l5_intel.policy_sim import simulate_solar_expansion
from gridos.l5_intel.regions import REGIONS


# ----------------------------------------------------------------------------- forecasting
def test_festival_features_fix_the_event_day_error_at_24h_and_7d_horizons():
    r = evaluate_horizons(REGIONS["NP"], horizons=(24, 168), train_days=300, test_days=45)
    for h in (24, 168):
        no, yes = r[h]["no_festival"], r[h]["with_festival"]
        assert yes["mape_event_days"] < 0.35 * no["mape_event_days"]
        assert yes["mape"] < no["mape"] and yes["mape"] < 4.0


def test_festival_calendar_csv_and_flags():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "cal.csv")
        open(p, "w").write("date,name\n2026-01-05,A\n2026-01-20,B\n")
        cal = FestivalCalendar.from_csv(p, dt.date(2026, 1, 1))
    assert cal.days == {4: "A", 19: "B"}
    hours = np.array([4 * 24 + 3, 2 * 24, 10 * 24])
    f = cal.flags(hours)
    assert f[0, 0] == 1 and f[1, 0] == 0 and f[1, 1] == 2 and f[2, 2] == 3      # 6 days since the event, capped at 3


def test_pv_and_wind_conversion_physics():
    assert pv_power([0, 500, 1000], [25, 25, 25], 100)[0] == 0
    p = pv_power([500, 1000, 1000], [25, 25, 45], 100)
    assert p[1] > p[0] > 0 and p[2] < p[1]                                 # hotter cells lose power
    w = wind_power([2, 3, 7.5, 12, 20, 26], 50)
    assert w[0] == 0 and w[1] == 0 and 0 < w[2] < 50 and w[3] == 50 and w[4] == 50 and w[5] == 0     # cut-in / rated / cut-out
    assert np.all(np.diff(wind_power(np.linspace(3, 12, 50), 50)) > 0)


def test_renewable_forecast_band_brackets_the_central_value():
    h = np.arange(48)
    f = RenewableForecast(200, 100).forecast(clear_sky_ghi(h), np.full(48, 30.0), np.full(48, 8.0))
    assert np.all(f["low"] <= f["total"] + 1e-9) and np.all(f["total"] <= f["high"] + 1e-9) and f["solar"].max() > 100


# ----------------------------------------------------------------------------- macro allocation
def test_macro_plan_balances_respects_limits_and_saves_money():
    R, L = demo_system()
    p = plan_macro(R, L)
    assert p.balance_error_mw < 1e-6 and p.saving > 0
    for l in L:
        assert np.max(np.abs(p.flows[(l.a, l.b)])) <= l.cap_mw + 1e-6
        assert np.max(np.abs(np.diff(p.flows[(l.a, l.b)]))) <= l.ramp_mw_h * (1 + 1e-6) + 1e-6 or l.ramp_mw_h >= 1e8
    assert p.flows[("A", "B")][12] > 0 and p.flows[("A", "C")][12] > 0           # solar exporter sends at midday
    iso = plan_macro(R, [])
    assert sum(v.sum() for v in p.unserved.values()) < sum(v.sum() for v in iso.unserved.values())


def test_without_interconnectors_the_plan_equals_the_isolated_cost():
    R, _ = demo_system()
    p = plan_macro(R, [])
    assert abs(p.saving) < 1e-6


def test_cross_border_trade_goes_from_cheap_to_expensive_region():
    h = 6
    cheap = MacroRegion("X", np.full(h, 100.0), np.zeros(h), 500, 20.0)
    dear = MacroRegion("Y", np.full(h, 300.0), np.zeros(h), 100, 120.0)
    p = plan_macro([cheap, dear], [Interconnector("X", "Y", 250, 0.95)])
    assert np.all(p.flows[("X", "Y")] > 249)                                    # the line is full
    assert np.allclose(p.dispatch["Y"], 300.0 - 250 * 0.95, atol=1e-6) and p.unserved["Y"].sum() < 1e-6


# ----------------------------------------------------------------------------- policy sandbox
def test_solar_expansion_scenario_reports_impact_and_upgrades():
    net = Network.from_json("ieee118")
    small = simulate_solar_expansion(net, 50, 20.0, "load")
    big = simulate_solar_expansion(net, 50, 60.0, "load")
    assert all(h.converged for h in small.scenario + big.scenario)
    assert max(h.max_loading_pct for h in small.base) < 100.0                  # base case is within its derived ratings
    assert len(big.upgrades) >= len(small.upgrades) >= 1
    assert big.upgrades[0].extra_mva > small.upgrades[0].extra_mva
    assert big.upgrades[0].hours_overloaded > 0 and big.total_solar_mw == 3000.0
    assert simulate_solar_expansion(net, 50, 20.0, "spread").upgrades != small.upgrades     # siting changes the answer


def test_zero_plants_changes_nothing():
    net = Network.from_json("ieee118")
    r = simulate_solar_expansion(net, 0, 20.0, "load")
    assert r.upgrades == [] and abs(r.scenario[12].max_loading_pct - r.base[12].max_loading_pct) < 1e-6


# ----------------------------------------------------------------------------- green audit
def test_green_share_is_audited_and_tamper_evident():
    g = GreenAccount()
    g.record("p1", {GenKind.SOLAR: 60.0, GenKind.WIND: 20.0, GenKind.THERMAL: 20.0})
    g.record("p2", {GenKind.HYDRO: 50.0, GenKind.GAS: 50.0})
    r = g.report()
    assert abs(r["green_pct"] - 65.0) < 1e-9 and r["chain_ok"] and r["total_mwh"] == 200.0
    assert 150 < r["carbon_intensity_g_per_kwh"] < 450
    g.entries[0].mwh_by_kind["thermal"] = 0.0
    assert not g.verify_chain()


# ----------------------------------------------------------------------------- fleet intelligence
def _fleet(n=5):
    auth = FleetAuthority()
    return auth, {f"n{i}": EdgeUpdater(f"n{i}", auth.public) for i in range(n)}


def test_signed_bundle_applies_and_weights_survive_the_wire():
    auth, nodes = _fleet(1)
    w = {"net": np.arange(6, dtype=np.float32).reshape(2, 3)}
    b = auth.issue({"rocof_df_hz": 0.25, "vcpi_act": 0.9, "vcpi_watch": 0.7}, w, now=1.0)
    b2 = ConfigBundle.from_wire(b.to_wire())
    assert b2.digest() == b.digest() and np.array_equal(b2.weights["net"], w["net"])
    nodes["n0"].apply(b2, 2.0)
    assert nodes["n0"].params["rocof_df_hz"] == 0.25 and nodes["n0"].version == 1


def test_edge_refuses_forged_replayed_expired_and_unsafe_bundles():
    auth, nodes = _fleet(1)
    n = nodes["n0"]
    good = auth.issue({"rocof_df_hz": 0.25}, now=1.0, ttl_s=100.0)
    evil = FleetAuthority("evil").issue({"rocof_df_hz": 0.25}, now=1.0)
    for bundle, now, why in ((evil, 2.0, "signature"), (good, 500.0, "expired")):
        try:
            n.apply(bundle, now); assert False
        except UpdateError as e:
            assert why in str(e)
    n.apply(good, 2.0)
    try:
        n.apply(good, 3.0); assert False
    except UpdateError as e:
        assert "replay" in str(e) or "rollback" in str(e)
    unsafe = auth.issue({"ufls_first_hz": 47.0, "vcpi_act": 1.5})
    try:
        n.apply(unsafe, 4.0); assert False
    except UpdateError as e:
        assert "envelope" in str(e)
    nan_w = auth.issue({"rocof_df_hz": 0.3}, {"w": np.array([np.nan, 1.0], dtype=np.float32)})
    try:
        n.apply(nan_w, 5.0); assert False
    except UpdateError:
        pass
    tampered = auth.issue({"rocof_df_hz": 0.3}); tampered.params["rocof_df_hz"] = 0.9
    try:
        n.apply(tampered, 6.0); assert False
    except UpdateError as e:
        assert "signature" in str(e)


def test_staged_rollout_promotes_good_and_rolls_back_bad_bundles():
    auth, nodes = _fleet(5)
    orch = FleetOrchestrator(auth, nodes)
    good = orch.rollout(auth.issue({"vcpi_act": 0.9, "vcpi_watch": 0.7}), lambda n: 1.0, 1.0)
    assert good.promoted and all(n.version == 1 for n in nodes.values())
    bad_b = auth.issue({"vcpi_act": 0.92})
    bad = orch.rollout(bad_b, lambda n: 0.5, 1.0)
    assert not bad.promoted and len(bad.rolled_back) == 1
    assert all(n.params["vcpi_act"] == 0.9 for n in nodes.values())              # canaries restored, rest never touched
    try:
        nodes["n0"].apply(bad_b, 1.0); assert False                              # the burned version cannot come back
    except UpdateError:
        pass


def test_envelope_is_local_and_cannot_be_changed_by_a_bundle():
    env = SafetyEnvelope()
    assert env.check({"limits": 1}) and env.check({"vcpi_watch": 0.9, "vcpi_act": 0.8})
    assert not env.check({"vcpi_watch": 0.7, "vcpi_act": 0.9})
