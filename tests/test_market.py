import numpy as np
import pytest
from gridos.l1_twin.powerflow import Network, dc_power_flow, PD, RATE_A
from gridos.l3_packets import market as M


@pytest.fixture(scope="module")
def net30():
    return Network.from_json("ieee30").with_derived_ratings(1.12, floor_mva=10.0)


def test_uncongested_market_has_one_price_equal_to_the_marginal_unit_and_no_rent():
    net = Network.from_json("ieee30"); net.branch[:, RATE_A] = 1e6
    r = M.clear(net)
    c = M.default_costs(net)
    assert np.ptp(r.lmp) < 1e-8 and not r.congested
    on = (r.pg > 1e-6) & (r.pg < M.gen_limits(net) - 1e-6)
    assert r.lmp[0] == pytest.approx(c[on].max(), abs=1e-6) or r.lmp[0] == pytest.approx(c[on][0], abs=1e-6) or on.sum() == 0 or abs(r.lmp[0] - c[on]).min() < 1e-6
    assert r.shed.sum() == pytest.approx(0, abs=1e-8) and r.pg.sum() == pytest.approx(net.bus[:, PD].sum(), rel=1e-9)
    assert M.settle(net, r)["congestion_rent"] == pytest.approx(0, abs=1e-5)


def test_dispatch_is_merit_order_when_uncongested():
    net = Network.from_json("ieee30"); net.branch[:, RATE_A] = 1e6
    r = M.clear(net); c = M.default_costs(net); lim = M.gen_limits(net)
    marginal = r.lmp[0]
    assert all(r.pg[g] >= lim[g] - 1e-6 for g in range(len(c)) if c[g] < marginal - 1e-9)       # cheaper than the price: at its limit
    assert all(r.pg[g] <= 1e-6 for g in range(len(c)) if c[g] > marginal + 1e-9)                  # dearer than the price: off


def test_congestion_separates_prices_and_settlement_identity_holds(net30):
    r = M.clear(net30)
    s = M.settle(net30, r)
    assert r.congested and np.ptp(r.lmp) > 1.0
    assert s["identity_gap"] < 1e-5                       # load payments - generator revenue = sum(flow * price difference)
    assert s["congestion_rent"] > 0 and s["revenue_adequate"] and s["generator_surplus"] >= -1e-6
    assert np.all(np.abs(r.flow) <= M.DCModel(net30).rate + 1e-6)


def test_lmp_equals_the_cost_of_one_more_mw_at_the_bus(net30):
    r = M.clear(net30)
    base = r.cost
    for bus_i in (3, 14, 25):
        n2 = net30.copy(); n2.bus[bus_i, PD] += 0.5
        d = (M.clear(n2).cost - base) / 0.5
        assert d == pytest.approx(r.lmp[bus_i], abs=1e-4)


def test_lodf_matches_a_brute_force_outage():
    net = Network.from_json("ieee30").with_derived_ratings(1.5)
    dc = M.DCModel(net); lodf = dc.lodf()
    _, f0 = dc_power_flow(net)
    for k in (0, 5, 12, 20):
        if np.isnan(lodf[0, k]):
            continue
        _, f1 = dc_power_flow(net.with_branch_out(k))
        pred = f0 + lodf[:, k] * f0[k]
        assert np.abs(np.delete(pred - f1, k)).max() < 1e-6


def test_n1_secure_dispatch_costs_more_and_survives_every_non_bridge_outage(net30):
    r0 = M.clear(net30, n1=False)
    r1 = M.clear(net30, n1=True)
    assert r1.cost >= r0.cost - 1e-6 and r1.contingency_rows > 0 and r1.binding_contingencies
    # brute-force check with real outages and the SCOPF dispatch
    dc = M.DCModel(net30); lim = dc.rate
    from gridos.l1_twin.powerflow import PG, G_STATUS
    n = net30.copy()
    for g in range(n.gen.shape[0]):
        n.gen[g, PG] = r1.pg[g]
    n.bus[:, PD] = net30.bus[:, PD] - r1.shed
    lodf = dc.lodf(); bad = 0; checked = 0
    for k in range(dc.m):
        if np.isnan(lodf[0, k]):
            continue
        _, f = dc_power_flow(n.with_branch_out(k)); checked += 1
        bad += int((np.abs(np.delete(f, k)) > np.delete(lim, k) + 1e-5).any())
    assert checked > 30 and bad == 0
    # the N-0 dispatch is not secure
    n0 = net30.copy()
    for g in range(n0.gen.shape[0]):
        n0.gen[g, PG] = r0.pg[g]
    bad0 = sum(int((np.abs(np.delete(dc_power_flow(n0.with_branch_out(k))[1], k)) > np.delete(lim, k) + 1e-5).any()) for k in range(dc.m) if not np.isnan(lodf[0, k]))
    assert bad0 > 0


def test_transfers_respect_atc_n1_and_bids(net30):
    r = M.clear(net30, n1=True)
    atc = M.available_transfer_capability(net30, r, 1, 29, n1=True)
    atc0 = M.available_transfer_capability(net30, r, 1, 29, n1=False)
    assert 0 <= atc["atc_n1_mw"] <= atc0["atc_n0_mw"] + 1e-9
    big = M.Transfer(1, 29, 1e4, name="big")
    cheap = M.Transfer(1, 29, 5.0, bid_usd_mwh=-1e6, name="lowbid")
    out = M.clear_transfers(net30, r, [cheap, big], n1=True)
    byname = {o["name"]: o for o in out["transfers"]}
    price = r.lmp[29] - r.lmp[1]
    assert byname["lowbid"]["price_usd_mwh"] == pytest.approx(price)
    assert (byname["lowbid"]["accepted_mw"] == 0 and "bid" in byname["lowbid"]["reason"]) if price > -1e6 else True
    assert byname["big"]["accepted_mw"] == pytest.approx(atc["atc_n1_mw"], abs=1e-6) and "capability" in byname["big"]["reason"]
    # after the accepted transfer every N-1 post-contingency flow is still within limits
    dc = M.DCModel(net30); f = out["final_flow"]; lodf = dc.lodf()
    for k in range(dc.m):
        if np.isnan(lodf[0, k]):
            continue
        post = f + lodf[:, k] * f[k]
        assert (np.abs(np.delete(post, k)) <= np.delete(dc.rate, k) + 1e-5).all()
