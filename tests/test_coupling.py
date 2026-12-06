import numpy as np
import pytest
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Generator
from gridos.common.types import GenKind
from gridos.l1_twin.powerflow import Network, partition_zones
from gridos.sim.scenarios import coupled_contingency, multi_area


def test_derived_ratings_make_n_minus_1_meaningful():
    from gridos.l1_twin.powerflow import n_minus_1
    rows = n_minus_1(Network.from_json("ieee30").with_derived_ratings(1.25))
    assert any(r["status"] == "violation" for r in rows) and any(r["status"] == "secure" for r in rows)


def test_zones_each_contain_generation():
    net = Network.from_json("ieee30")
    zones = partition_zones(net, 2)
    ids = {int(b) for z in zones for b in net.bus[z, 0]}
    assert len(ids) == net.n
    gen_buses = {int(g[0]) for g in net.gen}
    for z in zones:
        assert gen_buses & {int(b) for b in net.bus[z, 0]}


def test_tie_swing_shares_frequency_support_vs_frozen_schedule():
    r = multi_area()
    i, f = r["interconnected"], r["fixed_schedule"]
    assert i["f:Z1"].min() > f["f:Z1"].min() + 0.5            # neighbour's inertia/governors help
    assert i["f:Z0"].min() < f["f:Z0"].min()                  # ...and the neighbour pays for it


def test_agc_restores_frequency_and_tie_schedule_without_agc_it_drifts():
    with_agc = multi_area(agc=True)["interconnected"]
    without = multi_area(agc=False)["interconnected"]
    assert abs(with_agc["f:Z1"][-1] - 50) < 0.02 and abs(with_agc["tie_flow"][-1] - with_agc["tie_flow"][2]) < 1.0
    assert abs(without["f:Z1"][-1] - 50) > 0.05 and abs(without["tie_flow"][-1] - without["tie_flow"][2]) > 10


def test_network_and_frequency_twins_agree_on_boundary_flow():
    r = coupled_contingency(1.5, 0.5)
    assert abs(r["tie_flow"][-1] - r["pf_boundary_flow"][-1]) < 3.0        # MW, two independent models


def test_secure_case_no_trips_voltages_ok():
    r = coupled_contingency(1.5, 0.5)
    assert not r["events"] and np.nanmin(r["min_vm"]) > 0.95 and all(r["energized"].values())


def test_stressed_case_cascades_to_islanding_and_blackout():
    r = coupled_contingency(1.08, 1.5)
    kinds = [e[1] for e in r["events"]]
    assert "TRIP" in kinds and r["lost_load_mw"] > 0 and not all(r["energized"].values())


def test_area_collapses_without_voltage_source():
    a = Area("x", generators=[Generator("g", GenKind.GAS, 10, inertia_h=3)])
    a.trip_generator("g")
    a.step(0.1)
    assert not a.energized
