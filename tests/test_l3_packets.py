import pytest
from gridos.common.types import EnergyPacket, Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.grid import GridTwin, Tie
from gridos.l3_packets.router import EnergyRouter
from gridos.sim.scenarios import cross_border


def twin3():
    tw = GridTwin()
    for n in "ABC": tw.add_area(Area(n, 50.0))
    tw.add_tie(Tie("A", "B", 100, "AC", 100)); tw.add_tie(Tie("B", "C", 100, "AC", 100)); tw.add_tie(Tie("A", "C", 60, "AC", 100))
    return tw


def test_energy_conservation():
    tw = twin3(); r = EnergyRouter(tw)
    res = r.route([EnergyPacket("A", "C", 120)], {"A": 500})
    assert res.delivered_mw == pytest.approx(120, rel=1e-6) and res.sent_mw > res.delivered_mw
    assert res.sent_mw - res.delivered_mw == pytest.approx(res.loss_mw)


def test_capacity_split_over_paths():
    tw = twin3(); r = EnergyRouter(tw)
    res = r.route([EnergyPacket("A", "C", 140)], {"A": 500})
    paths = {tuple(a.path) for a in res.allocations}
    assert ("A", "C") in paths and ("A", "B", "C") in paths
    for (u, v), f in res.edge_flow_mw.items():
        assert f <= r.cap[(u, v)] + 1e-6


def test_priority_wins_scarce_source():
    tw = twin3(); r = EnergyRouter(tw)
    hosp = EnergyPacket("A", "B", 80, priority=Priority.CRITICAL)
    ev = EnergyPacket("A", "C", 80, priority=Priority.DEFERRABLE)
    res = r.route([ev, hosp], {"A": 85})
    assert hosp.packet_id not in res.unmet and ev.packet_id in res.unmet


def test_green_only_blocked_without_green_surplus():
    tw = twin3(); r = EnergyRouter(tw)
    res = r.route([EnergyPacket("A", "B", 10, green_only=True)], {"A": 100}, {"A": 0})
    assert res.delivered_mw == 0


def test_ttl_expiry():
    tw = twin3(); r = EnergyRouter(tw)
    res = r.route([EnergyPacket("A", "B", 10, ttl_s=10)], {"A": 100}, now_s=100)
    assert res.delivered_mw == 0


def test_cross_border_hvdc_and_balance():
    x = cross_border(); res, tw = x["result"], x["twin"]
    assert not res.unmet
    assert any(a.path == ["UAE", "KSA"] for a in res.allocations)       # 50 -> 60 Hz via HVDC
    net = sum(a.tie_import_mw for a in tw.areas.values())
    assert net == pytest.approx(-res.loss_mw, abs=1e-6)                # only losses leave the system
    assert x["carbon"].verify_chain() and x["carbon"].total_avoided_t > 0
