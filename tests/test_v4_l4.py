"""V4 layer 4: AC-OPF, state estimation, latency tiers."""
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from gridos.l1_twin.powerflow import PMAX, PMIN, QMAX, QMIN, VMAX, VMIN, Network, ac_power_flow
from gridos.l4_ai.acopf import QUAD_COST_IEEE14, solve_acopf, verify
from gridos.l4_ai.state_estimation import Estimator, Meas, Unobservable, full_measurement_set
from gridos.l4_ai.tiers import Plan, Reflex, Setpoint, Tier, TieredController, TierViolation


def _case14_matpower() -> Network:
    n = Network.from_json("ieee14")
    n.bus[:, VMAX], n.bus[:, VMIN] = 1.06, 0.94
    for k, (pmx, qmx, qmn) in enumerate([(332.4, 10, 0), (140, 50, -40), (100, 40, 0), (100, 24, -6), (100, 24, -6)]):
        n.gen[k, PMAX], n.gen[k, PMIN], n.gen[k, QMAX], n.gen[k, QMIN] = pmx, 0, qmx, qmn
    return n


# ---------------------------------------------------------------------------------------------------------------- AC-OPF
def test_acopf_matches_matpower_optimum_and_is_verified_by_newton_raphson():
    n = _case14_matpower()
    r = solve_acopf(n, QUAD_COST_IEEE14)
    assert r.converged
    assert r.cost == pytest.approx(8081.53, rel=2e-4)                   # MATPOWER case14 OPF optimum
    v = verify(n, r)
    assert v.max_mismatch_mw < 1e-3 and not v.violations
    assert r.solve_s < 2.0                                              # operational-loop budget


def test_acopf_agrees_with_pandapower_opf():
    pp = pytest.importorskip("pandapower")
    import warnings
    import pandapower.networks as pn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = pn.case14()
        pp.runopp(net)
    ours = solve_acopf(_case14_matpower(), QUAD_COST_IEEE14).cost
    assert ours == pytest.approx(float(net.res_cost), rel=1e-4)


def test_acopf_respects_a_binding_line_limit():
    n = _case14_matpower()
    free = solve_acopf(n, QUAD_COST_IEEE14)
    n.branch[0, 5] = 120.0                                              # squeeze the main corridor (MVA)
    tight = solve_acopf(n, QUAD_COST_IEEE14)
    assert tight.converged and tight.cost > free.cost
    v = verify(n, tight)
    assert v.max_branch_loading <= 1.001 and not v.violations


# ---------------------------------------------------------------------------------------------------------------- state estimation
@pytest.mark.parametrize("case", ["ieee14", "ieee118"])
def test_state_estimation_recovers_the_state(case):
    n = Network.from_json(case)
    pf = ac_power_flow(n)
    est = Estimator(n)
    exact = est.estimate(full_measurement_set(n, pf.v, noise=False))
    assert exact.converged and np.max(np.abs(exact.v - pf.v)) < 1e-9
    noisy = est.estimate(full_measurement_set(n, pf.v, rng=np.random.default_rng(1)))
    assert np.sqrt(np.mean((noisy.vm - np.abs(pf.v)) ** 2)) < 2e-3
    assert not noisy.bad_data_suspected                                   # honest noise passes the chi-square test
    assert noisy.solve_s < 2.0


def test_bad_data_is_detected_identified_and_removed():
    n = Network.from_json("ieee14")
    pf = ac_power_flow(n)
    est = Estimator(n)
    ms = full_measurement_set(n, pf.v, rng=np.random.default_rng(3))
    k = next(i for i, m in enumerate(ms) if m.kind == "pf" and m.idx == 5)
    ms[k] = replace(ms[k], value=ms[k].value + 0.6)                       # a 60 MW error on one flow meter
    naive = est.estimate(ms, remove_bad=False)
    assert naive.bad_data_suspected
    cleaned = est.estimate(ms)
    assert [(m.kind, m.idx) for m in cleaned.removed] == [("pf", 5)]
    assert np.sqrt(np.mean((cleaned.vm - np.abs(pf.v)) ** 2)) < 2e-3


def test_unobservable_set_is_refused():
    n = Network.from_json("ieee14")
    with pytest.raises(Unobservable):
        Estimator(n).estimate([Meas("vm", 0, 1.0, 0.01), Meas("p", 3, -0.4, 0.01)])


# ---------------------------------------------------------------------------------------------------------------- latency tiers
def fast_underfreq(m):
    if m is not None and m["f"] < 47.5:
        return Reflex("TRIP", "gen1", "under-frequency")
    return None


def fast_uses_numpy(m):
    import numpy as np  # noqa: F401  (forbidden in the reflex tier)
    return None


def fast_sleeps(m):
    time.sleep(0.001)
    return None


def fast_returns_setpoint(m):
    return Setpoint("bess", 1.0, "MW", 5.0)


def test_registration_enforces_the_tier_rules():
    tc = TieredController()
    tc.register(Tier.FAST, "FREQ", fast_underfreq, 0.002)
    with pytest.raises(TierViolation, match="forbidden"):
        tc.register(Tier.FAST, "FREQ", fast_uses_numpy, 0.002)
    with pytest.raises(TierViolation, match="forbidden"):
        tc.register(Tier.FAST, "FAULT", fast_sleeps, 0.002)
    with pytest.raises(TierViolation, match="not a fast-tier"):
        tc.register(Tier.FAST, "ACOPF", fast_underfreq, 0.002)           # optimisation in the reflex loop
    with pytest.raises(TierViolation, match="period"):
        tc.register(Tier.FAST, "FREQ", fast_underfreq, 0.5)
    with pytest.raises(TierViolation, match="not a operational-tier|operational"):
        tc.register(Tier.OPERATIONAL, "FORECAST", lambda s: None, 1.0)


def test_a_tier_can_only_emit_its_own_action_type():
    tc = TieredController()
    h = tc.register(Tier.FAST, "FREQ", fast_returns_setpoint, 0.002)
    with pytest.raises(TierViolation, match="only Reflex"):
        tc._invoke(h, {"f": 50.0})


def test_late_output_is_discarded_not_applied():
    tc = TieredController()

    def slow_opf(s):
        time.sleep(0.05)
        return Setpoint("bess", 5.0, "MW", 1.0)

    h = tc.register(Tier.OPERATIONAL, "ACOPF", slow_opf, 0.1)
    import gridos.l4_ai.tiers as T
    old = T.SPECS[Tier.OPERATIONAL]
    T.SPECS[Tier.OPERATIONAL] = T.TierSpec(old.period_s, 0.01, old.purposes)       # deadline 10 ms for this test
    try:
        assert tc._invoke(h, {}) is None
    finally:
        T.SPECS[Tier.OPERATIONAL] = old
    assert h.stats.overruns == 1 and h.stats.discarded == 1 and not tc.actions


def test_fast_loop_is_not_delayed_by_a_stalled_slow_tier():
    tc = TieredController()
    gate = threading.Event()

    def stalled_planner(s):
        gate.wait(3.0)                                                   # a planner stuck for seconds
        return Plan(3600.0, {})

    tc.register(Tier.PLANNING, "FORECAST", stalled_planner, 60.0)
    h = tc.register(Tier.FAST, "FREQ", fast_underfreq, 0.002)
    tc.snapshot.put(local={"f": 47.0})
    tc.start()
    try:
        time.sleep(0.6)
    finally:
        gate.set()
        tc.stop()
    rep = tc.report()["fast_underfreq"]
    assert rep["calls"] > 100 and rep["overruns"] == 0
    assert rep["p99_ms"] < 10.0
    assert any(isinstance(a, Reflex) for _, a, _ in tc.actions)


def test_operational_tier_runs_real_state_estimation_and_acopf_inside_its_deadline():
    n = _case14_matpower()
    pf = ac_power_flow(n)
    est = Estimator(n)
    ms = full_measurement_set(n, pf.v, rng=np.random.default_rng(2))
    tc = TieredController()

    def se(s):
        r = est.estimate(ms)
        return Setpoint("estimated_vm_min", float(r.vm.min()), "pu", 2.0)

    def opf(s):
        r = solve_acopf(n, QUAD_COST_IEEE14)
        return Setpoint("pg_slack", float(r.pg_mw[0]), "MW", 2.0)

    h1 = tc.register(Tier.OPERATIONAL, "STATE_ESTIMATION", se, 0.5, "se")
    h2 = tc.register(Tier.OPERATIONAL, "ACOPF", opf, 1.0, "opf")
    for h in (h1, h2):
        assert tc._invoke(h, {}) is not None and h.stats.overruns == 0
    assert h1.stats.durations_s[0] < 2.0 and h2.stats.durations_s[0] < 2.0
