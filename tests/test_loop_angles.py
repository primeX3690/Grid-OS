import numpy as np
import pytest
from gridos.common.types import Priority
from gridos.l1_twin.components import LoadBlock
from gridos.l1_twin.multiarea import MultiAreaSystem
from gridos.l1_twin.powerflow import Network
from gridos.l1_twin.zonegraph import build_multizone
from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.sim.scenarios import build_demo_area, merit_order_dispatch


def triangle(meshed: bool):
    A, B, C = (build_demo_area(n) for n in "ABC")
    for a in (A, B, C):
        merit_order_dispatch(a, a.nominal_load_mw)
        for g in a.generators:
            g.p = g.p_set if g.synchronous else g.p_max * g.avail * g.curtail
    ms = MultiAreaSystem({"A": A, "B": B, "C": C})
    ties = [ms.add_tie("A", "B", 800.0, 60.0), ms.add_tie("B", "C", 800.0, -20.0), ms.add_tie("C", "A", 800.0, -40.0)]
    if meshed:
        ms.enable_zone_angles()
    return ms, ties, [EdgeAgent(x, secondary=False, synthetic_inertia=False) for x in (A, B, C)], A


def run_triangle(meshed: bool, dt=0.05, T=40.0):
    ms, ties, ag, A = triangle(meshed)
    res = []
    for i in range(int(T / dt)):
        t = i * dt
        if abs(t - 3) < dt / 2:
            A.loads.append(LoadBlock("surge", 60.0, Priority.NORMAL))
        if abs(t - 5) < dt / 2:
            ties[1].in_service = False                                    # B-C open for 15 s
        if abs(t - 20) < dt / 2:
            ties[1].in_service = True
        for a in ag:
            a.step(dt)
        ms.step(dt)
        res.append(ms.loop_report()["residual_rad"])
    return ms, ties, np.array(res)


def test_kirchhoff_holds_at_every_step_with_zone_angles_even_while_a_tie_is_open():
    ms, ties, r = run_triangle(True)
    assert r.max() < 1e-12
    assert ms.loop_report()["cycles"] == 1


def test_legacy_per_tie_integration_drifts_when_a_tie_is_open():
    ms, ties, r = run_triangle(False)
    assert r[int(4 / 0.05)] < 1e-3 and r[-1] > 5e-3                       # starts consistent, drifts once B-C stops integrating


def test_reclosed_tie_carries_the_true_angle_difference():
    ms, ties, _ = run_triangle(True)
    th = ms.theta
    assert ties[1].delta == pytest.approx(th["B"] - th["C"] + ties[1].phi, abs=1e-12)
    ms_l, ties_l, _ = run_triangle(False)
    # the legacy angle across the re-closed tie ignores what happened while open: it differs from the loop-consistent value
    assert abs(ties_l[1].delta - ties[1].delta) > 2e-3


def test_meshed_ieee118_zone_graph_starts_loop_consistent_and_keeps_the_network_flows():
    net = Network.from_json("ieee118").with_derived_ratings(1.6)
    sim_l, zg, _ = build_multizone(net, 4, meshed_angles=False)
    sim_m, _, _ = build_multizone(net, 4, meshed_angles=True)
    assert not zg.is_tree
    rl, rm = sim_l.msys.loop_report(), sim_m.msys.loop_report()
    assert rl["cycles"] == rm["cycles"] == 1
    assert rl["residual_rad"] > 0.01 and rm["residual_rad"] < 1e-12       # initial boundary flows are not Kirchhoff-consistent; the potential fit fixes the dynamics
    assert rm["physical_mismatch_rad"] == pytest.approx(rl["physical_mismatch_rad"], rel=1e-9)   # the inconsistency is reported (phi), not hidden
    for tie_m, tie_l in zip(sim_m.msys.ties, sim_l.msys.ties):
        assert tie_m.flow_mw == pytest.approx(tie_l.flow_mw)
        assert np.sin(tie_m.delta) * tie_m.stiffness_mw_rad == pytest.approx(tie_m.flow_mw, abs=1e-6)


def test_radial_zone_graph_has_zero_offsets_and_identical_dynamics():
    net = Network.from_json("ieee118").with_derived_ratings(1.6)
    sim_m, zg, _ = build_multizone(net, 2, meshed_angles=True)
    assert zg.is_tree and all(abs(t.phi) < 1e-12 for t in sim_m.msys.ties)
    assert sim_m.msys.loop_report()["cycles"] == 0
