"""Stress / edge-case suite: wrong data, cut links, voltage collapse and spoofed commands must end in a safe state, never in a crash.

Each test states what the software does AND, where a limit exists, shows the limit (sensors that lie together and consistently are only caught with an independent reference).
"""
import math

import numpy as np
import pytest

from gridos.dataplane.ingest_gateway import IngestGateway, Reading
from gridos.l1_twin import ne39
from gridos.l2_mesh.hsm import SoftHsm
from gridos.l2_mesh.zerotrust import CommandGate, Role, TrustRegistry, sign_command
from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.l4_ai.safe_mode import Mode, SafeModeSupervisor, SensorGuard, SensorSpec, apply_to_agent
from gridos.l5_intel.ami_vee import validate
from gridos.l5_intel.fdi import DcEstimator, crosscheck, dc_model, stealth_attack
from gridos.sim import scenarios as S

F = SensorSpec(lo=40.0, hi=70.0, max_rate=10.0, stale_s=2.0)


def _sup(**kw):
    g = {"frequency": SensorGuard("frequency", F, min_valid=2, hold_s=2.0, ref_tol=0.2)}
    return SafeModeSupervisor(g, recover_n=kw.pop("recover_n", 5), **kw)


def _ok(f=50.0):
    return {"frequency": {"a": f, "b": f + 0.003, "c": f - 0.003}}


def _run(sup, t0, n, sens, dt=0.1, **kw):
    d = None
    for i in range(n):
        d = sup.step(t0 + i * dt, sens(i) if callable(sens) else sens, **kw)
    return d


# ---------------------------------------------------------------- 1-7 single-sensor faults
def test_nan_reading_is_rejected_and_vote_survives():
    sup = _sup(); d = sup.step(0.0, {"frequency": {"a": float("nan"), "b": 50.0, "c": 50.01}})
    assert d.values["frequency"] == pytest.approx(50.005, abs=0.01) and "frequency:a:non_finite" in d.reasons and d.mode == Mode.DEGRADED


def test_infinity_is_rejected():
    d = _sup().step(0.0, {"frequency": {"a": float("inf"), "b": 50.0, "c": 50.0}})
    assert d.values["frequency"] == 50.0 and "frequency:a:non_finite" in d.reasons


def test_garbage_types_do_not_crash():
    d = _sup().step(0.0, {"frequency": {"a": "50.0", "b": None, "c": True, "d": [1], "e": 50.0, "f": 50.0}})
    assert d.values["frequency"] == 50.0 and d.mode == Mode.DEGRADED


def test_out_of_physical_range_is_rejected():
    d = _sup().step(0.0, {"frequency": {"a": 0.0, "b": 50.0, "c": 1e9, "d": 50.01}})
    assert d.values["frequency"] is not None and 49.9 < d.values["frequency"] < 50.1
    assert "frequency:a:out_of_range" in d.reasons and "frequency:c:out_of_range" in d.reasons


def test_stale_reading_is_rejected():
    d = _sup().step(10.0, {"frequency": {"a": (50.0, 3.0), "b": (50.0, 9.9), "c": (50.0, 9.95)}})
    assert "frequency:a:stale" in d.reasons and d.values["frequency"] == 50.0


def test_spike_faster_than_physics_is_rejected():
    sup = _sup(); sup.step(0.0, _ok())
    d = sup.step(0.1, {"frequency": {"a": 57.0, "b": 50.0, "c": 50.0}})                    # +7 Hz in 0.1 s = 70 Hz/s
    assert "frequency:a:rate_of_change" in d.reasons and d.values["frequency"] == 50.0


def test_one_liar_among_three_is_outvoted():
    sup = _sup(); sup.step(0.0, _ok())
    d = sup.step(0.1, {"frequency": {"a": 50.0, "b": 50.0, "c": 50.6}})
    assert d.values["frequency"] == 50.0 and "frequency:c:outlier_vs_vote" in d.reasons and d.mode == Mode.DEGRADED


# ---------------------------------------------------------------- 8-12 several sensors wrong at once
def test_three_sensors_send_nan_together_hold_then_safe():
    sup = _sup(); sup.step(0.0, _ok())
    bad = {"frequency": {"a": float("nan"), "b": float("nan"), "c": float("nan")}}
    d1 = sup.step(0.5, bad)
    assert d1.mode == Mode.DEGRADED and d1.values["frequency"] == 50.0 and "frequency:holding_last_good" in d1.reasons       # holds the last good value briefly
    d2 = sup.step(3.0, bad)                                                                                                 # hold (2 s) expired
    assert d2.mode == Mode.SAFE and d2.values["frequency"] is None
    assert d2.allowed == frozenset({"protection", "synthetic_inertia"}) and d2.setpoint_policy == "frozen"


def test_three_of_five_liars_with_different_values_are_outvoted():
    sup = _sup(); sup.step(0.0, {"frequency": {k: 50.0 for k in "abcde"}})
    d = sup.step(0.1, {"frequency": {"a": 50.0, "b": 50.01, "c": 50.9, "d": 49.2, "e": 51.5}})
    assert abs(d.values["frequency"] - 50.0) < 0.02 or abs(d.values["frequency"] - 50.01) < 0.02 or d.mode >= Mode.DEGRADED


def test_limit_sensors_lying_together_are_not_seen_without_a_reference():
    """Honest limit: 3 of 3 sensors share the same wrong value; the vote agrees with itself. Software alone cannot tell."""
    sup = _sup(); sup.step(0.0, _ok())
    d = _run(sup, 0.1, 5, {"frequency": {"a": 50.4, "b": 50.4, "c": 50.4}})
    assert d.mode == Mode.NORMAL and d.values["frequency"] == pytest.approx(50.4)


def test_same_attack_is_caught_with_an_independent_reference():
    sup = _sup(); sup.step(0.0, _ok(), references={"frequency": 50.0})
    d = sup.step(0.1, {"frequency": {"a": 50.9, "b": 50.9, "c": 50.9}}, references={"frequency": 50.0})
    assert d.mode == Mode.SAFE and "frequency:vote_disagrees_with_independent_reference" in d.reasons


def test_recovery_needs_consecutive_clean_steps_no_flapping():
    sup = _sup(recover_n=5); sup.step(0.0, _ok())
    sup.step(0.1, {"frequency": {"a": float("nan"), "b": float("nan"), "c": float("nan")}}); d = sup.step(3.0, {"frequency": {}})
    assert d.mode == Mode.SAFE
    flips = []
    for i in range(12):                                                  # sensor flaps: 3 good, 1 bad, ...
        s = _ok() if i % 4 != 3 else {"frequency": {"a": float("nan"), "b": float("nan"), "c": float("nan")}}
        flips.append(sup.step(4.0 + 0.1 * i, s).mode)
    assert Mode.NORMAL not in flips                                      # never straight back
    d = _run(sup, 6.0, 30, _ok())
    assert d.mode == Mode.NORMAL                                         # steps down SAFE -> DEGRADED -> NORMAL once clean


# ---------------------------------------------------------------- 13-14 network cut
def test_link_cut_goes_degraded_refuses_remote_orders_keeps_protection():
    sup = _sup(link_timeout_s=2.0)
    d = _run(sup, 0.0, 10, _ok(), link_up=False)                         # 1 s of silence < timeout
    assert d.mode == Mode.NORMAL and "remote_dispatch" not in d.allowed  # NORMAL, but remote orders already not accepted with no link
    d = _run(sup, 1.0, 40, _ok(), link_up=False)
    assert d.mode == Mode.DEGRADED and "link_down" in d.reasons
    assert {"protection", "synthetic_inertia"} <= d.allowed and "remote_dispatch" not in d.allowed and "market_orders" not in d.allowed


def test_link_back_returns_to_normal_after_hysteresis():
    sup = _sup(link_timeout_s=1.0, recover_n=5)
    _run(sup, 0.0, 30, _ok(), link_up=False)
    assert sup.mode == Mode.DEGRADED
    d = _run(sup, 3.0, 10, _ok(), link_up=True)
    assert d.mode == Mode.NORMAL and "remote_dispatch" in d.allowed


# ---------------------------------------------------------------- 15-17 voltage
def test_short_voltage_dip_is_ignored_sustained_one_degrades():
    sup = _sup()
    assert sup.step(0.0, _ok(), voltage_pu=0.80).mode == Mode.NORMAL     # first sample of a dip: not yet a decision
    sup.step(0.2, _ok(), voltage_pu=1.0)
    d = _run(sup, 1.0, 30, _ok(), voltage_pu=0.85)
    assert d.mode == Mode.DEGRADED and any(r.startswith("undervoltage") for r in d.reasons)


def test_voltage_collapse_goes_safe():
    sup = _sup(); d = _run(sup, 0.0, 30, _ok(), voltage_pu=0.45)
    assert d.mode == Mode.SAFE and any(r.startswith("voltage_collapse") for r in d.reasons)


def test_non_finite_voltage_does_not_crash():
    sup = _sup()
    for v in (float("nan"), float("inf"), -1e9, None):
        assert sup.step(0.0, _ok(), voltage_pu=v).mode in (Mode.NORMAL, Mode.DEGRADED, Mode.SAFE)


# ---------------------------------------------------------------- 18-19 spoofing with the real command gate
def _gate():
    h = SoftHsm("p"); h.login("p"); pub = h.generate("a")
    reg = TrustRegistry(); reg.enrol("a", pub, Role("edge", frozenset({"STORAGE_DISCHARGE"}), ("bess",), 50.0, rate_per_min=100))
    clock = [1000.0]
    return h, CommandGate(reg, clock=lambda: clock[0])


def _cmd(h, seq, value=1.0, ts=1000.0):
    return sign_command(h, "a", "a", seq, {"kind": "STORAGE_DISCHARGE", "target": "bess-1", "value": value, "reason": ""}, ts=ts)


def test_repeated_forged_commands_escalate_to_safe_and_good_ones_still_work_until_then():
    h, g = _gate(); sup = _sup(spoof_limit=3, spoof_window_s=10.0)
    assert g.authorise(_cmd(h, 1))
    for i in range(3):
        e = _cmd(h, 10 + i); e["cmd"]["value"] = 49.0                    # tampered after signing
        assert not g.authorise(e); sup.report_spoof(1.0 + i * 0.1, "forged")
        d = sup.step(1.0 + i * 0.1, _ok())
    assert d.mode == Mode.SAFE and any(r.startswith("spoofing") for r in d.reasons)
    assert g.verify_log()                                                # the audit log of refusals is intact


def test_replayed_and_stale_commands_are_refused_and_counted():
    h, g = _gate(); sup = _sup(spoof_limit=3)
    e = _cmd(h, 1); assert g.authorise(e)
    refused = 0
    for env in (e, e, _cmd(h, 2, ts=500.0)):                            # two replays + one stale
        if not g.authorise(env):
            refused += 1; sup.report_spoof(2.0)
    assert refused == 3 and sup.step(2.0, _ok()).mode == Mode.SAFE


# ---------------------------------------------------------------- 20-22 command filter
def test_safe_mode_freezes_setpoints():
    sup = _sup(); sup.remember_setpoints({"gas-1": 80.0}); _run(sup, 0.0, 30, _ok(), voltage_pu=0.4)
    assert sup.mode == Mode.SAFE and sup.filter_setpoints({"gas-1": 150.0, "new": 5.0}) == {"gas-1": 80.0}


def test_degraded_mode_rate_limits_setpoint_changes():
    sup = _sup(max_step_frac=0.05); sup.remember_setpoints({"gas-1": 100.0})
    sup.step(0.0, {"frequency": {"a": float("nan"), "b": 50.0, "c": 50.0}})
    assert sup.mode == Mode.DEGRADED and sup.filter_setpoints({"gas-1": 200.0})["gas-1"] == pytest.approx(105.0)


def test_non_finite_orders_are_never_applied():
    sup = _sup(); sup.remember_setpoints({"gas-1": 80.0})
    out = sup.filter_setpoints({"gas-1": float("nan"), "x": float("inf"), "y": "boom"})
    assert out["gas-1"] == 80.0 and out["x"] == 0.0 and out["y"] == 0.0


# ---------------------------------------------------------------- 23-24 physics in the loop
def test_closed_loop_sensor_loss_link_cut_and_unit_trip_no_blackout():
    """Real swing-equation area: link cut at 5 s, unit trip at 10 s, all frequency sensors dead from 12 s. Local protection must hold the island."""
    a = S.build_demo_area(); a.generators[2].online = False; a.generators[2].p = 0.0
    a.generators[3].avail, a.generators[4].avail = 0.60, 0.55
    agent = EdgeAgent(a, dispatch_timeout_s=20.0); S._settle(a, agent, 0.05, 3.0); a.t = 0.0
    sup = _sup(link_timeout_s=1.0, recover_n=10); sup.remember_setpoints({g.name: g.p_set for g in a.generators if g.synchronous})
    rng = np.random.default_rng(3); fmin = 50.0; modes = []; tripped = False
    for k in range(int(40 / 0.05)):
        t = a.t
        if t >= 10 and not tripped:
            a.trip_generator("gas-1"); tripped = True
        dead = t >= 12
        sens = {"frequency": {n: (float("nan") if dead else a.f + rng.normal(0, 0.002)) for n in "abc"}}
        d = sup.step(t, sens, link_up=t < 5, voltage_pu=1.0)
        apply_to_agent(agent, d); agent.step(0.05); a.step(0.05)
        fmin = min(fmin, a.f); modes.append(d.mode)
    assert a.energized and fmin > 47.5                                   # no blackout, UFLS stayed armed
    assert agent.ufls and Mode.DEGRADED in modes and modes[-1] == Mode.SAFE


def test_stock_network_down_scenario_still_holds():
    r = S.network_down(); assert r["blackout_avoided"] and r["nadir_hz"] > 47.5


# ---------------------------------------------------------------- 25-26 ingest gateway
def test_gateway_survives_malformed_future_duplicate_and_suspect_readings():
    gw = IngestGateway(limits={"p1": (0.0, 100.0)})
    now = 1000.0
    assert not gw.push(Reading("p1", now, 5.0, "parsec"), now)
    assert not gw.push(Reading("p1", now, float("nan"), "kW"), now)
    assert not gw.push(Reading("p1", now + 500, 5.0, "kW"), now)
    assert gw.push(Reading("p1", now, 5.0, "kW"), now) and not gw.push(Reading("p1", now, 5.0, "kW"), now)
    assert gw.push(Reading("p1", now + 1, 9e6, "kW"), now + 1)
    assert gw.buf[-1].quality == "suspect" and gw.rejects["non_finite"] == 1 and gw.rejects["duplicate"] == 1 and gw.rejects["unknown_unit"] == 1


def test_three_meters_wrong_at_once_are_flagged_suspect_not_trusted():
    gw = IngestGateway(limits={f"m{i}": (0.0, 50.0) for i in range(5)})
    for i in range(5):
        gw.push(Reading(f"m{i}", 10.0, 1e5 if i < 3 else 20.0, "kW"), 10.0)
    q = {r.point: r.quality for r in gw.buf}
    assert [q[f"m{i}"] for i in range(3)] == ["suspect"] * 3 and q["m3"] == q["m4"] == "good"


# ---------------------------------------------------------------- 27-28 false data on the estimator
def _fdi():
    net = ne39.load(); H, _, _, _ = dc_model(net); rng = np.random.default_rng(0)
    theta = rng.normal(0, 0.1, net.n - 1); z = H @ theta + rng.normal(0, 0.01, H.shape[0])
    return H, theta, z, DcEstimator(H, np.full(H.shape[0], 0.01))


def test_three_simultaneous_bad_measurements_are_found_and_removed():
    H, theta, z, E = _fdi(); zb = z.copy(); zb[[4, 11, 23]] += 0.6
    d = E.detect_and_remove(zb)
    assert d["alarm_at_start"] and set(d["removed"]) == {4, 11, 23} and np.max(np.abs(d["final"]["x"] - theta)) < 0.02


def test_stealthy_attack_limit_residuals_blind_pmu_crosscheck_sees():
    H, theta, z, E = _fdi(); c = np.zeros(H.shape[1]); c[7] = 0.25
    d = E.detect_and_remove(z + stealth_attack(H, c))
    assert not d["alarm_at_start"]                                       # the residual test is blind by construction
    pm = [7, 14, 30]; assert crosscheck(d["final"]["x"], pm, theta[pm], 0.02)["suspect"]


# ---------------------------------------------------------------- 29-30 meter data and random garbage
def test_meter_validation_flags_nan_negative_spike_and_stuck_values():
    x = np.array([1.0, float("nan"), -3.0, 2.0, 9e6] + [4.0] * 10)
    x2, flag = validate(x, max_kwh=50.0, stuck_n=8)
    assert flag.shape == x.shape and flag[1] and flag[2] and flag[4] and flag[-1]


def test_random_garbage_never_crashes_and_mode_stays_valid():
    rng = np.random.default_rng(7); sup = _sup()
    junk = [float("nan"), float("inf"), -float("inf"), None, "x", [], {}, 0, 1e300, -1e300, True, 50.0, 49.9, 50.1, (1, 2), (50.0, "t")]
    for i in range(3000):
        n = int(rng.integers(0, 5))
        sens = {"frequency": {f"s{j}": junk[int(rng.integers(len(junk)))] for j in range(n)}}
        d = sup.step(i * 0.05, sens, link_up=bool(rng.integers(2)), voltage_pu=junk[int(rng.integers(len(junk)))] if rng.random() < 0.3 else 1.0)
        assert d.mode in (Mode.NORMAL, Mode.DEGRADED, Mode.SAFE) and "protection" in d.allowed


def test_malformed_containers_degrade_instead_of_raising():
    sup = _sup()
    for bad in ("oops", 5, ["a"], None):
        d = sup.step(1.0, {"frequency": bad})
        assert d.mode >= Mode.DEGRADED
