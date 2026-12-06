import numpy as np
import pytest
from gridos.l1_twin.powerflow import PD, Network
from gridos.l3_packets import uc
from gridos.l3_packets.market import DCModel

DT = 0.25


def scenario(ramp_scale=0.25, T=24, steep=0.5):
    net = Network.from_json("ieee30").with_derived_ratings(1.3, floor_mva=15.0)
    t = np.arange(T)
    scale = 0.50 + 0.50 / (1 + np.exp(-(t - 14) / steep))
    c = uc.default_costs(net)
    kinds = [None] * 6
    for r, g in enumerate(np.argsort(c)):
        kinds[g] = ["coal", "coal", "coal", "coal", "coal", "gas"][r]
    units = uc.unit_types(net, dt_h=DT, kinds=kinds)
    for u in units:
        u.ramp_up *= ramp_scale; u.ramp_down *= ramp_scale
    uc.initial_state(net, units, scale[0])
    return net, scale, units


@pytest.fixture(scope="module")
def solved():
    net, scale, units = scenario()
    return net, scale, units, uc.commit(net, scale, units, dt_h=DT, time_limit_s=30)


def test_every_period_balances_and_units_respect_pmin_pmax_and_ramps(solved):
    net, scale, units, r = solved
    assert np.allclose(r.p.sum(axis=1) + r.shed.sum(axis=1), r.demand, atol=1e-5)
    for g, up in enumerate(units):
        on = r.u[:, g] > 0.5
        assert np.all(r.p[on, g] >= up.pmin - 1e-6) and np.all(r.p[on, g] <= up.pmax + 1e-6) and np.all(r.p[~on, g] <= 1e-6)
    assert uc.ramp_violations(r.p, units) == 0
    assert r.shed.sum() < 1e-6


def test_ignoring_ramps_gives_schedules_no_unit_can_follow_and_ramps_cost_money(solved):
    net, scale, units, r = solved
    st = uc.static_dispatch_series(net, scale, units)
    free = uc.commit(net, scale, units, dt_h=DT, ramping=False, time_limit_s=30, price=False)
    assert uc.ramp_violations(st, units) >= 1 and uc.ramp_violations(free.p, units) >= 1
    assert r.cost > free.cost + 1.0                                         # honouring the ramp limits is not free
    assert r.info["ramp_binding_rows"] >= 1


def test_min_up_and_min_down_time_are_respected(solved):
    net, scale, units, r = solved
    for g, up in enumerate(units):
        u = np.concatenate([[up.u0], r.u[:, g]])
        for t in range(1, len(u)):
            if u[t] > u[t - 1]:                                              # start-up at t -> stays on min_up periods
                assert u[t:t + up.min_up].min() == 1 or t + up.min_up > len(u)
            if u[t] < u[t - 1]:
                assert u[t:t + up.min_down].max() == 0 or t + up.min_down > len(u)


def test_reserve_headroom_is_kept(solved):
    net, scale, units, r = solved
    head = (r.u * np.array([u.pmax for u in units])).sum(axis=1) - r.p.sum(axis=1)
    assert np.all(head >= 0.05 * r.demand - 1e-5)


def test_lmp_is_the_marginal_cost_of_demand_at_the_bus_including_ramp_effects(solved):
    net, scale, units, r = solved
    for bus_i in (4, 15, 25):
        d = 0.5
        n2 = net.copy(); n2.bus[bus_i, PD] += d
        if n2.bus[bus_i, PD] <= 0:
            continue
        r2 = uc.commit(n2, scale, units, dt_h=DT, fixed_u=r.u, price=False, time_limit_s=30)
        num = (r2.cost - r.cost) / d
        pred = float((scale * r.lmp[:, bus_i]).sum() * DT)
        assert num == pytest.approx(pred, rel=2e-3, abs=0.05)


def test_ramp_scarcity_moves_prices_and_makewhole_uplift_is_nonnegative(solved):
    net, scale, units, r = solved
    flat = uc.commit(net, scale, units, dt_h=DT, ramping=False, time_limit_s=30)
    assert np.ptp(r.lmp.mean(axis=1)) > 1.0
    assert not np.allclose(r.lmp, flat.lmp)                                 # ramp limits change the price path
    assert r.uplift["total"] >= 0 and all(x >= -1e-9 for x in r.uplift["by_unit"])
    assert r.uplift["revenue"] + r.uplift["total"] >= r.uplift["cost"] - 1e-6


def test_n1_security_adds_post_contingency_rows_and_never_cheapens_the_schedule():
    net, scale, units = scenario(ramp_scale=1.0, T=8)
    net = Network.from_json("ieee30").with_derived_ratings(1.05, floor_mva=10.0)
    scale = np.full(8, 1.0)
    base = uc.commit(net, scale, units, dt_h=DT, n1=False, time_limit_s=30, price=False)
    sec = uc.commit(net, scale, units, dt_h=DT, n1=True, time_limit_s=30, price=False)
    assert sec.cost >= base.cost - 1e-6
    dc = DCModel(net); lodf = dc.lodf()
    for t in range(8):
        for k in np.where(dc.live)[0]:
            if np.isnan(lodf[0, k]):
                continue
            post = sec.flow[t] + lodf[:, k] * sec.flow[t][k]
            post[k] = 0
            assert np.all(np.abs(post) <= dc.rate + 1e-4)


def test_flows_respect_ratings_every_period(solved):
    net, scale, units, r = solved
    dc = DCModel(net)
    assert np.all(np.abs(r.flow) <= dc.rate + 1e-5)


def test_rolling_horizon_matches_the_full_solve_on_a_small_case_within_a_few_percent():
    net, scale, units = scenario()
    full = uc.commit(net, scale, units, dt_h=DT, time_limit_s=30, price=False)
    roll = uc.commit_rolling(net, scale, units, window=12, advance=6, dt_h=DT, time_limit_s=30, price=False)
    assert roll.p.shape == full.p.shape and uc.ramp_violations(roll.p, units) == 0
    assert np.allclose(roll.p.sum(axis=1) + roll.shed.sum(axis=1), roll.demand, atol=1e-5)
    assert roll.cost >= full.cost - 1e-6 and roll.cost <= 1.05 * full.cost                          # the horizon is shorter, so it cannot beat the global optimum, and should be close


def test_ieee118_rolling_horizon_is_feasible_at_full_system_size():
    net = Network.from_json("ieee118").with_derived_ratings(1.4, floor_mva=60.0)
    t = np.arange(16)
    scale = 0.7 + 0.3 / (1 + np.exp(-(t - 8) / 1.2))
    units = uc.unit_types(net, dt_h=DT)
    uc.initial_state(net, units, scale[0])
    r = uc.commit_rolling(net, scale, units, window=8, advance=4, dt_h=DT, time_limit_s=30, mip_gap=1e-2, warm_lp=True)
    dc = DCModel(net)
    assert r.p.shape == (16, len(units)) and uc.ramp_violations(r.p, units) == 0 and r.shed.sum() < 1e-6
    assert np.allclose(r.p.sum(axis=1), r.demand, atol=1e-5) and np.all(np.abs(r.flow) <= dc.rate + 1e-4)
    for g, up in enumerate(units):                                                                 # stitched schedule honours pmin/pmax and the initial state
        on = r.u[:, g] > 0.5
        assert np.all(r.p[on, g] >= up.pmin - 1e-6) and np.all(r.p[:, g] <= up.pmax + 1e-6) and np.all(r.p[~on, g] <= 1e-6)
