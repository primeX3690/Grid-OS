import numpy as np
import pytest
from gridos.l1_twin.powerflow import Network
from gridos.l1_twin.zonegraph import ZoneGraph, build_multizone
from gridos.sim.zone_study import exchange_study, multizone_trip


@pytest.fixture(scope="module")
def runs():
    return {ce: multizone_trip(couple_every_s=ce, duration_s=12.0) for ce in (0.5, 0.1)}


def test_zone_graph_has_one_node_per_zone_and_edges_only_where_branches_cross():
    net = Network.from_json("ieee118").with_derived_ratings(1.6)
    sim, zg, _ = build_multizone(net, 4)
    assert zg.n_zones == 4 and len(sim.msys.areas) == 4 and len(sim.ties) == len(zg.edges) == len(sim.msys.ties)
    A = zg.adjacency()
    assert (A == A.T).all() and A.sum() // 2 == sum(n for _, _, n in zg.edges)        # every boundary branch counted once
    assert not zg.is_tree                                                                 # IEEE-118 split in 4 has a zone loop
    sim3, zg3, _ = build_multizone(net, 3)
    assert len(sim3.msys.areas) == 3


def test_more_than_two_zones_share_a_disturbance(runs):
    r = runs[0.5]
    assert r["zones"] == 4 and len(r["nadir_hz"]) == 4
    assert all(v < 50.0 for v in r["nadir_hz"].values())                                  # every zone feels the loss (inertia/governor sharing)
    assert min(r["nadir_hz"], key=r["nadir_hz"].get) == "Z1"                              # ... and the zone that lost the unit dips most
    assert all(abs(v - 50.0) < 0.05 for v in r["final_hz"].values())


def test_tie_flows_start_at_the_network_flows_and_the_mismatch_is_reported_not_hidden(runs):
    r = runs[0.1]
    assert max(r["initial_tie_vs_network_mw"]) < 2.0
    assert len(r["max_tie_vs_network_mw"]) == len(r["edges"]) and max(r["max_tie_vs_network_mw"]) > 5.0     # angle-model vs network solve do diverge under the swing


def test_sub_second_exchange_converges_to_the_same_dynamics(runs):
    a, b = runs[0.5], runs[0.1]
    assert max(abs(a["nadir_hz"][k] - b["nadir_hz"][k]) for k in a["nadir_hz"]) < 0.02
    assert len(b["result"]["t"]) == 5 * len(a["result"]["t"]) or abs(len(b["result"]["t"]) - 5 * len(a["result"]["t"])) <= 5


def test_pipelined_exchange_keeps_exactly_once_and_deadlines_at_100ms():
    rows = {r["loss"]: r for r in exchange_study(0.1)}
    assert all(r["exactly_once_in_order"] and r["delivered"] == 300 for r in rows.values())
    assert rows[0.0]["deadline_miss_frac"] == 0 and rows[0.0]["retransmissions"] == 0
    assert rows[0.1]["deadline_miss_frac"] < 0.15 and rows[0.3]["deadline_miss_frac"] > rows[0.1]["deadline_miss_frac"]


def test_serial_ack_waiting_is_the_bottleneck_and_50ms_under_loss_is_beyond_this_arq():
    serial = {r["loss"]: r for r in exchange_study(0.1, pipelined=False)}
    piped = {r["loss"]: r for r in exchange_study(0.1, pipelined=True)}
    assert serial[0.3]["deadline_miss_frac"] > 0.9 > piped[0.3]["deadline_miss_frac"]
    assert {r["loss"]: r for r in exchange_study(0.05)}[0.3]["deadline_miss_frac"] > 0.9       # documented limit
