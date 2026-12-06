import numpy as np
import pytest

from gridos.dataplane.ingest_gateway import IngestGateway, Reading
from gridos.l4_ai.control_envelope import ACTIONS, LINKS, assess, matrix, p_in_time
from gridos.l4_ai.feeder_reconfig import Branch, Net, feasible, flow, reconfigure, switching_plan, _tree
from gridos.l5_intel.ami_vee import align_scada_kw, estimate, quality_report, usable_mask, validate
from gridos.profiles import capabilities


# ---------------------------------------------------------------- ingest
def test_gateway_normalises_units_and_rejects_bad_input():
    g = IngestGateway(limits={"m": (0, 100)})
    assert g.push(Reading("m", 100.0, 5000, "W", 101.0)) and not g.push(Reading("m", 100.0, 5.0, "kW", 101.0))      # same timestamp: duplicate
    assert not g.push(Reading("m", 110.0, float("nan"), "kW", 111.0)) and not g.push(Reading("m", 500.0, 1, "kW", 111.0)) and not g.push(Reading("m", 120.0, 1, "furlong", 121.0))
    assert g.push(Reading("m", 90.0, 500000, "W", 111.0))                                  # accepted but flagged: 500 kW outside the limits
    out = g.release(200.0)
    assert [r.ts for r in out] == [90.0, 100.0] and out[0].quality == "suspect" and out[1].value == pytest.approx(5.0)
    assert g.rejects["duplicate"] == 1 and g.rejects["non_finite"] == 1 and g.rejects["future_timestamp"] == 1 and g.rejects["unknown_unit"] == 1


def test_gateway_restores_event_order_and_tracks_latency_and_staleness():
    g = IngestGateway(reorder_window_s=10.0, stale_s=300.0)
    for ts in (50.0, 20.0, 40.0, 10.0, 30.0):
        g.push(Reading("p", ts, ts, "kW", ts + 3.0))
    assert [r.ts for r in g.release(100.0)] == [10.0, 20.0, 30.0, 40.0, 50.0] and g.out_of_order >= 2
    assert g.latency_stats()["p50_s"] == pytest.approx(3.0) and g.clock_skew("p") == pytest.approx(3.0)
    assert g.stale_points(1000.0) == ["p"] and g.stale_points(60.0) == []
    assert g.release(100.0) == []                                                              # nothing is delivered twice


# ---------------------------------------------------------------- VEE
def test_vee_marks_gaps_estimates_short_by_interpolation_and_long_by_profile():
    x = np.tile(np.linspace(1, 3, 96), 5); truth = x.copy(); x[100:103] = np.nan; x[200:230] = np.nan
    v, f = validate(x, 10.0); e, f2 = estimate(v, f)
    assert (f2[100:103] == "estimated").all() and (f2[200:230] == "estimated").all() and not np.isnan(e).any()
    assert np.max(np.abs(e[100:103] - truth[100:103])) < 0.05 and np.max(np.abs(e[200:230] - truth[200:230])) < 1e-9       # profile fill is exact on a periodic series
    q = quality_report(f2); assert q["estimated_pct"] == pytest.approx(100 * 33 / 480) and q["good_pct"] + q["estimated_pct"] == pytest.approx(100.0)


def test_vee_validation_catches_negative_oversize_and_stuck_values():
    x = np.array([1.0, -2.0, 50.0, 2.0] + [3.0] * 12 + [4.0])
    v, f = validate(x, 10.0, stuck_n=8)
    assert f[1] == "invalid" and f[2] == "invalid" and (f[4:16] == "invalid").sum() >= 8 and f[0] == ""


def test_scada_alignment_and_gate():
    kw = np.full(900 * 4, 40.0)                                                                # 1 s samples for an hour at 40 kW
    assert np.allclose(align_scada_kw(kw, 1.0, 900.0), [10.0] * 4)
    flag = np.array([""] * 12, dtype="<U9"); flag[3:9] = "estimated"
    m = usable_mask(flag, window=4, max_est_frac=0.25)
    assert m[0] and m[11] and not m[5]


# ---------------------------------------------------------------- control envelope
def test_protection_and_ride_through_can_never_be_central_but_slow_actions_can():
    M = matrix()
    assert not any(M["line_protection_trip"].values()) and not any(M["dc_voltage_sag_ride_through"].values())
    assert all(M["feeder_reconfiguration"].values()) and all(M["meter_remote_disconnect"].values()) and M["agc_setpoint"]["cellular_4g"]
    assert M["ufls_stage_trip"]["fibre_wan"] and not M["ufls_stage_trip"]["cellular_4g"]
    assert M["cascade_load_shed_central"]["fibre_wan"] and not M["cascade_load_shed_central"]["cellular_4g"]      # the 0.5 s breaker timer


def test_in_time_probability_follows_retries_and_loss():
    assert p_in_time(1.0, 0.6, 0.03) == 0.0                                                    # round trip 1.2 s > 1 s: not even one try
    a, b = p_in_time(30.0, 0.6, 0.03), p_in_time(30.0, 0.6, 0.3)
    assert 1 - 1e-6 < a <= 1.0 and b < a
    v = assess("line_protection_trip", "fibre_wan"); assert not v.centralisable and "must be local" in v.reason
    assert assess("feeder_reconfiguration", "cellular_4g").centralisable
    assert set(ACTIONS) >= {"agc_setpoint", "ufls_stage_trip"} and "cellular_4g" in LINKS


# ---------------------------------------------------------------- feeder reconfiguration
def _net(remote=True, tie_rating=400.0):
    br = [Branch("s1", "S1", "a", 0.5, 0.3), Branch("s2", "a", "b", 0.5, 0.3), Branch("s3", "b", "c", 0.5, 0.3), Branch("t1", "S2", "d", 0.5, 0.3), Branch("s4", "d", "e", 0.5, 0.3),
          Branch("s5", "e", "c", 0.5, 0.3, closed=False, remote=remote, rating_a=tie_rating)]
    return Net(11.0, {"a": (300, 100), "b": (300, 100), "c": (900, 300), "d": (200, 60), "e": (200, 60)}, ["S1", "S2"], br)


def test_radiality_check_rejects_loops_and_islands():
    n = _net()
    assert _tree(n, {"s1", "s2", "s3", "t1", "s4"}) is not None
    assert _tree(n, {"s1", "s2", "s3", "t1", "s4", "s5"}) is None                              # a loop
    assert _tree(n, {"s1", "s2", "t1", "s4", "s5"}) is not None                                # the other radial arrangement
    assert _tree(n, {"s1", "s2", "t1", "s4"}) is None                                          # node c unserved


def test_reconfiguration_lowers_losses_keeps_limits_and_serves_every_load():
    n = _net(); r = reconfigure(n)
    assert r["improved"] and r["best"]["loss_kw"] < r["base"]["loss_kw"] and r["best"]["v_min_pu"] >= 0.95
    served = {x for x in n.nodes()} - set(n.sources)
    assert set(r["best"]["parent"]) == served
    assert feasible(n, r["best"]) and len(r["best_open"]) == 1
    # total source power matches the load plus the losses
    load_kw = sum(p for p, q in n.loads.values())
    assert sum(r["best"]["source_kw"].values()) == pytest.approx(load_kw + r["best"]["loss_kw"], rel=1e-6)


def test_balance_objective_and_remote_constraint_and_ratings():
    n = _net(); loss = reconfigure(n, "loss"); bal = reconfigure(n, "balance")
    assert max(bal["best"]["source_kw"].values()) <= max(loss["best"]["source_kw"].values()) + 1e-9
    assert not reconfigure(_net(remote=False))["improved"]
    tight = reconfigure(_net(tie_rating=50.0))
    assert tight["best_open"] is None or tight["best_open"] == ["s5"]                          # a tie that cannot carry the load is never chosen over keeping it open


def test_switching_order_make_before_break():
    n = _net(); plan = switching_plan(n, ["s5"], ["s3"]); hard = switching_plan(n, ["s5"], ["s3"], allow_parallel=False)
    assert plan["operations"] == [("close", "s5"), ("open", "s3")] and not plan["momentary_outage"]
    assert hard["operations"][0] == ("open", "s3") and hard["momentary_outage"]


def test_profiles_know_the_zero_install_limits():
    c = capabilities({"existing_scada_hub", "feeder_meter", "dt_meter", "smart_meter"})
    assert "central_theft_localisation" in c["enabled"] and "ami_energy_balance_with_vee" in c["enabled"]
    assert c["blocked_by_missing_hardware"]["feeder_reconfiguration"] == ["remote_tie_switch", "rtu"]
    assert "protection_and_fast_control" in c["blocked_by_missing_hardware"] and "phase_switching" in c["blocked_by_missing_hardware"]
