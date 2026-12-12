"""Design-note part 2, Layer 4: kinetic loop (GOOSE), storage allocation, renewable ramp coordination, priority scheduling, P2P."""
import random

import networkx as nx
import numpy as np

from gridos.l1_twin.iec61850 import decode_frame
from gridos.l4_ai.cascade_protection import Action
from gridos.l4_ai.anomaly_trigger import Trigger
from gridos.l4_ai.islanding import IslandPlan
from gridos.l4_ai.kinetic import Feeder, GooseTripSink, KineticLoop, RecordingSink
from gridos.l4_ai.p2p import DistributedBalancer, to_packets
from gridos.l4_ai.priority_sched import plan_shed
from gridos.l4_ai.renewable_coord import RampLimiter
from gridos.l4_ai.storage_alloc import StorageAllocator, StorageController, StorageUnit
from gridos.sim.scenarios import _settle, build_demo_area


# ----------------------------------------------------------------------------- kinetic loop
def _island_action():
    plan = IslandPlan(frozenset({"B"}), [("A", "B", 120, 100), ("C", "B", 30, 100)], 300, 480, 180, 0, {}, 0, 150, 150, 0.7, True, 1.0)
    return Action(1.0, Trigger(1.0, "PHASE", "ACT", "A-B", 40.0, "REROUTE"), "ISLAND", plan, 180.0)


def test_kinetic_loop_opens_every_cut_breaker_and_limits_chatter():
    sink = RecordingSink()
    loop = KineticLoop(sink, max_ops_per_min=1)
    cmds = loop.handle(_island_action())
    assert sorted(c.target for c in cmds) == ["A-B", "C-B"] and all(c.kind == "OPEN_BREAKER" for c in cmds)
    assert loop.handle(_island_action()) == [] and loop.refused                       # anti-chatter: same breakers, same minute
    assert all(c.issued_us >= 0 for c in sink.sent) and loop.loop_us < 50_000


def test_kinetic_commands_can_be_carried_as_goose_frames():
    sink = GooseTripSink(operation_mode="CLOSED_LOOP")
    KineticLoop(sink).handle(_island_action())
    assert len(sink.frames) == 2
    pdu = decode_frame(sink.frames[0])
    assert pdu is not None


# ----------------------------------------------------------------------------- storage
def _units():
    return [StorageUnit("li-1", 40, 100, soc=0.7), StorageUnit("li-2", 20, 40, soc=0.3),
            StorageUnit("hydro", 60, 600, soc=0.6, ramp_mw_s=2.0)]


def test_allocation_closes_the_gap_water_filling_and_respects_limits():
    al = StorageAllocator(_units()).allocate(50.0, dt=1.0)
    assert al.residual_mw == 0.0 and abs(sum(al.set_mw.values()) - 50.0) < 1e-9
    assert al.set_mw["hydro"] <= 2.0 + 1e-9                         # hydro ramp limit
    assert al.set_mw["li-1"] > al.set_mw["li-2"]                    # fuller / larger headroom unit carries more
    big = StorageAllocator(_units()).allocate(500.0, dt=1.0)
    assert big.residual_mw > 0 and abs(big.covered_mw + big.residual_mw - 500.0) < 1e-9     # shortfall reported, not hidden


def test_surplus_is_absorbed_and_full_units_are_skipped():
    us = _units(); us[0].soc = 0.95
    al = StorageAllocator(us).allocate(-20.0, dt=1.0)
    assert abs(sum(al.set_mw.values()) + 20.0) < 1e-9 and al.set_mw["li-1"] == 0.0


def test_storage_controller_arrests_a_solar_drop():
    def run(ctrl):
        a = build_demo_area(); _settle(a, None, 0.1, 60)
        c = StorageController(a) if ctrl else None
        fmin = 99.0
        for k in range(600):
            if k == 50:
                next(g for g in a.generators if g.name == "solar-1").avail *= 0.5
            a.step(0.1)
            if c:
                c.step(0.1)
            fmin = min(fmin, a.f)
        return fmin
    assert run(True) > run(False) + 1.0 and run(True) > 49.3


# ----------------------------------------------------------------------------- renewable coordination
def test_ramp_limiter_keeps_the_ramp_inside_the_limit_and_balances_energy():
    raw = np.concatenate([np.full(60, 100.0), np.full(300, 30.0), np.full(120, 100.0)])         # 70 MW cloud step, 1 s samples
    res = RampLimiter(limit_mw_min=10.0, storage_mw=80.0, storage_mwh=40.0, soc0_mwh=20.0).run(raw, 1.0)
    assert res.raw_max_ramp_mw_min >= 3000 and res.out_max_ramp_mw_min <= 10.0 + 1e-6
    assert res.balance_error(raw) < 1e-9 and np.all(res.soc_mwh >= -1e-9)
    assert res.delivered.max() <= 100.0 + 1e-9


def test_ramp_limiter_runs_out_of_storage_and_says_so():
    raw = np.concatenate([np.full(10, 100.0), np.full(1800, 0.0)])
    res = RampLimiter(limit_mw_min=2.0, storage_mw=50.0, storage_mwh=0.5, soc0_mwh=0.5).run(raw, 1.0)
    assert res.out_max_ramp_mw_min > 2.0 and res.soc_mwh.min() >= -1e-9          # empty storage -> ramp limit can no longer be held
    assert res.balance_error(raw) < 1e-9


# ----------------------------------------------------------------------------- priority scheduling reused
def test_scheduler_blackout_risk_keeps_protected_classes_at_100_percent():
    loads = {"hospital": 40, "data_center": 60, "defence": 30, "heavy_industry": 200, "residential": 500, "commercial": 150}
    p = plan_shed(loads, 250.0)
    served = {k: 1 - p.by_class[k] / v for k, v in loads.items()}
    assert all(served[k] == 1.0 for k in ("hospital", "data_center", "defence", "heavy_industry"))
    assert served["residential"] < 1.0 and p.feasible


# ----------------------------------------------------------------------------- P2P balancing
def _maxflow(caps, bal):
    D = nx.DiGraph()
    for (a, b), c in caps.items():
        D.add_edge(a, b, capacity=c); D.add_edge(b, a, capacity=c)
    for k, v in bal.items():
        if v > 0: D.add_edge("S", k, capacity=v)
        elif v < 0: D.add_edge(k, "T", capacity=-v)
    return nx.maximum_flow_value(D, "S", "T")


def test_local_push_relabel_matches_centralised_max_flow_on_random_networks():
    for seed in range(40):
        rng = random.Random(seed)
        n = rng.randint(4, 12)
        g = nx.connected_watts_strogatz_graph(n, 3, 0.3, seed=seed)
        caps = {(f"n{a}", f"n{b}"): rng.uniform(10, 80) for a, b in g.edges}
        bal = {f"n{i}": rng.uniform(-100, 100) for i in range(n)}
        res = DistributedBalancer(caps).solve(bal)
        assert abs(res.matched_mw - _maxflow(caps, bal)) < 1e-6
        for (a, b), f in res.edge_flow.items():                                    # capacity respected
            assert f <= caps.get((a, b), caps.get((b, a))) + 1e-9


def test_p2p_works_with_no_central_node_and_yields_packets():
    caps = {("A", "B"): 50.0, ("B", "C"): 50.0, ("C", "D"): 30.0}
    bal = {"A": 40.0, "B": 0.0, "C": 0.0, "D": -35.0}                               # A must reach D through two relays
    res = DistributedBalancer(caps).solve(bal)
    assert abs(res.matched_mw - 30.0) < 1e-9 and abs(res.unmet_mw["D"] - 5.0) < 1e-9     # limited by C-D
    pk = to_packets(res, bal)
    assert len(pk) == 1 and pk[0].source == "A" and pk[0].dest == "D" and abs(pk[0].power_mw - 30.0) < 1e-9
