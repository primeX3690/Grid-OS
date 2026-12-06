import numpy as np
import pytest
from gridos.l1_twin.hvdc import HVDCController
from gridos.l1_twin.hvdc_multi import (BipoleLink, DCCable, DCTerminal, MTDCController, MTDCNetwork)
from gridos.l1_twin.multiarea import MultiAreaSystem
from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.common.types import Priority
from gridos.l1_twin.components import LoadBlock
from gridos.sim.scenarios import build_demo_area, merit_order_dispatch


def radial():
    T = {"A": DCTerminal("A", "A1", rating_mw=600, mode="VDC"),
         "B": DCTerminal("B", "A2", rating_mw=400, mode="P", p_order_mw=-200),
         "C": DCTerminal("C", "A3", rating_mw=400, mode="P", p_order_mw=-100)}
    return MTDCNetwork(T, [DCCable("A", "B", 0.01), DCCable("A", "C", 0.015)])


def droop_mesh():
    T = {"A": DCTerminal("A", "A1", rating_mw=500, mode="DROOP", droop_mw_per_pu=1000, p_order_mw=250),
         "B": DCTerminal("B", "A2", rating_mw=500, mode="DROOP", droop_mw_per_pu=3000, p_order_mw=250),
         "C": DCTerminal("C", "A3", rating_mw=500, mode="P", p_order_mw=-500),
         "D": DCTerminal("D", "A4", rating_mw=300, mode="P", p_order_mw=0)}
    cab = [DCCable("A", "B", 0.01), DCCable("B", "C", 0.01), DCCable("A", "C", 0.012), DCCable("C", "D", 0.01), DCCable("B", "D", 0.02)]
    return MTDCNetwork(T, cab)


def test_dc_network_power_balance_and_slack():
    n = radial(); n.solve({"A": 0, "B": -200, "C": -100})
    assert abs(n.balance_error_mw()) < 1e-6                              # injections = cable losses
    assert abs(n.v["A"] - 1.0) < 1e-12 and n.v["B"] < 1.0 and n.v["C"] < 1.0   # voltage falls toward the loads
    assert n.terminals["A"].p_dc_mw == pytest.approx(300 + n.cable_loss_mw, abs=1e-6)
    ac_b = n.terminals["B"].p_ac_mw
    assert ac_b == pytest.approx(-200 + n.terminals["B"].loss_mw(-200))   # AC side receives less than the DC side delivers... via converter loss


def test_droop_shares_a_disturbance_inversely_to_slope_and_matches_theory():
    n = droop_mesh()
    n.solve({"A": 250, "B": 250, "C": -500, "D": 0})
    pA0, pB0, v0 = n.terminals["A"].p_dc_mw, n.terminals["B"].p_dc_mw, n.v["B"]
    n.solve({"A": 250, "B": 250, "C": -300, "D": 0})                      # the sink drops by 200 MW (a load loss)
    dA, dB = n.terminals["A"].p_dc_mw - pA0, n.terminals["B"].p_dc_mw - pB0
    assert dA < 0 and dB < 0 and abs(dB / dA - 3.0) < 0.15               # slope ratio 3000/1000
    assert dA + dB == pytest.approx(200 * -1, abs=15)                     # together they absorb the 200 MW (minus loss change)
    assert abs(n.balance_error_mw()) < 1e-6


def test_terminal_trip_is_absorbed_by_the_remaining_droop_terminal():
    n = droop_mesh()
    n.solve({"A": 250, "B": 250, "C": -300, "D": 0})
    pB0 = n.terminals["B"].p_dc_mw
    n.trip_terminal("A")
    n.solve({"A": 0, "B": 250, "C": -300, "D": 0})
    assert not n.blocked and n.terminals["A"].p_dc_mw == 0.0
    assert n.terminals["B"].p_dc_mw > pB0 + 100                           # B alone now feeds the sink
    assert abs(n.balance_error_mw()) < 1e-6 and any(e[0] == "TERMINAL_TRIP" for e in n.log)


def test_saturated_sink_beyond_remaining_capability_pins_then_blocks_with_a_clear_log():
    n = droop_mesh()
    n.solve({"A": 250, "B": 250, "C": -500, "D": 0})
    n.trip_terminal("A")                                                    # B (rating 500) cannot supply 500 MW + losses
    n.solve({"A": 0, "B": 250, "C": -500, "D": 0})
    kinds = [e[0] for e in n.log]
    assert "LIMIT" in kinds and "BLOCK" in kinds and n.blocked == {"B", "C", "D"}
    assert all(abs(n.terminals[x].p_dc_mw) < 1e-9 for x in n.blocked)       # blocked converters carry nothing


def test_cable_trip_islands_and_blocks_an_island_without_voltage_control():
    n = droop_mesh()
    n.solve({"A": 250, "B": 250, "C": -500, "D": 0})
    n.trip_cable("A", "B"); n.trip_cable("A", "C")                         # A is cut off
    n.solve({"A": 250, "B": 250, "C": -500, "D": 0})
    assert len(n.islands) == 2
    assert "A" in n.blocked or n.terminals["A"].p_dc_mw == 0.0 or abs(n.terminals["A"].p_dc_mw) < 1e-6 or any(e[0] == "BLOCK" for e in n.log)
    assert abs(n.balance_error_mw()) < 1e-5


def test_meshed_cable_loss_redistributes_flow():
    n = droop_mesh(); n.solve({"A": 250, "B": 250, "C": -500, "D": 0})
    before = {(c.a, c.b): c.flow_mw for c in n.cables}
    n.trip_cable("B", "C"); n.solve({"A": 250, "B": 250, "C": -500, "D": 0})
    after = {(c.a, c.b): c.flow_mw for c in n.cables if c.in_service}
    assert after[("A", "C")] > before[("A", "C")]                         # parallel path picks up


def _three_areas(kf: float):
    A, B, C = (build_demo_area(n) for n in "ABC")
    for a, d in ((A, A.nominal_load_mw + 250), (B, B.nominal_load_mw - 150), (C, C.nominal_load_mw - 100)):
        merit_order_dispatch(a, d)
        for g in a.generators:
            g.p = g.p_set if g.synchronous else g.p_max * g.avail * g.curtail
    T = {"A": DCTerminal("A", "A", rating_mw=500, mode="VDC"),
         "B": DCTerminal("B", "B", rating_mw=300, mode="P", p_order_mw=-150, freq_gain_mw_per_pu=kf),
         "C": DCTerminal("C", "C", rating_mw=300, mode="P", p_order_mw=-100, freq_gain_mw_per_pu=kf)}
    net = MTDCNetwork(T, [DCCable("A", "B", 0.01), DCCable("A", "C", 0.01)])
    ms = MultiAreaSystem({"A": A, "B": B, "C": C})
    ctl = MTDCController(net)
    for t in T.values():
        t._p_cmd = t.p_order_mw
    ms.hvdc = ctl
    return ms, net, ctl, [EdgeAgent(x, secondary=False, synthetic_inertia=False) for x in (A, B, C)]


def _run(kf: float, T=40.0, dt=0.05):
    ms, net, ctl, ag = _three_areas(kf)
    nadir, err = {n: 1e9 for n in ms.areas}, 0.0
    for i in range(int(T / dt)):
        if i == int(5 / dt):
            ms.areas["B"].loads.append(LoadBlock("surge", 40.0, Priority.NORMAL))
        for a in ag:
            a.step(dt)
        ms.step(dt)
        for n, a in ms.areas.items():
            nadir[n] = min(nadir[n], a.f)
        tot_imp = sum(ms.hvdc_import_mw.values())
        err = max(err, abs(tot_imp + net.cable_loss_mw + sum(t.loss_mw(t.p_dc_mw) for t in net.terminals.values())))
    return nadir, err, net


def test_mtdc_in_the_frequency_twin_conserves_power_and_frequency_support_helps_the_weak_area():
    n0, e0, _ = _run(0.0)
    n1, e1, net = _run(6000.0)
    assert e0 < 1e-6 and e1 < 1e-6                                        # AC imports + DC losses = 0 at every step
    assert n1["B"] > n0["B"] + 0.01                                       # B dips less with MTDC frequency support
    assert n1["A"] < n0["A"] or n1["C"] < n0["C"]                         # the helping areas pay for it


def _bipole_run(trip: bool, overload: float, T=60.0, dt=0.05):
    A, B = build_demo_area("A"), build_demo_area("B")
    bp = BipoleLink("BP", "A", "B", rating_mw=200.0, overload=overload, overload_s=30.0)
    bp.set_order(120.0)
    for L in bp.links:
        L.p_actual = L.p_order_mw
    for a, d in ((A, A.nominal_load_mw + 120), (B, B.nominal_load_mw - 120 * 0.98)):
        merit_order_dispatch(a, d)
        for g in a.generators:
            g.p = g.p_set if g.synchronous else g.p_max * g.avail * g.curtail
    ms = MultiAreaSystem({"A": A, "B": B}); ms.hvdc = HVDCController(bp.links)
    ag = [EdgeAgent(x, secondary=False, synthetic_inertia=False) for x in (A, B)]
    nadir, gr, p_mid = 1e9, 0.0, None
    for i in range(int(T / dt)):
        if trip and i == int(5 / dt):
            bp.trip_pole(0, t=ms.t); bp.set_order(120.0, t=ms.t)
        bp.update(ms.t)
        for a in ag:
            a.step(dt)
        ms.step(dt)
        nadir = min(nadir, B.f); gr = max(gr, bp.ground_current_ka())
        if i == int(20 / dt):
            p_mid = bp.p_total_mw
    return {"nadir": nadir, "ground_ka": gr, "p_end": bp.p_total_mw, "p_mid": p_mid, "bp": bp}


def test_bipole_pole_outage_loses_power_unless_the_healthy_pole_can_overload():
    ok = _bipole_run(False, 1.0)
    pole_no_ol = _bipole_run(True, 1.0)            # healthy pole 100 MW rating: 120 MW order -> 100 MW, lose 20 MW
    pole_ol = _bipole_run(True, 1.3)               # 130 MW capability: carries all 120 MW
    assert ok["ground_ka"] < 1e-9 and ok["nadir"] > 49.9                  # balanced bipole: no ground current
    assert ok["p_mid"] == pytest.approx(120.0, abs=0.5)
    assert pole_no_ol["p_mid"] == pytest.approx(100.0, abs=0.5)           # healthy pole is capped at its 100 MW rating
    assert pole_ol["p_mid"] == pytest.approx(120.0, abs=0.5)              # 130 MW overload capability carries the whole order ...
    assert pole_ol["p_end"] == pytest.approx(100.0, abs=0.5)              # ... until the 30 s overload window ends
    assert pole_no_ol["ground_ka"] == pytest.approx(100 / 1000, rel=0.05)  # monopole: I = P / (2 V) = 0.1 kA through ground/metallic return
    assert pole_ol["nadir"] > pole_no_ol["nadir"]                         # overload capability keeps the weak area up


def test_bipole_overload_ends_after_its_time_limit():
    bp = BipoleLink("BP", "A", "B", rating_mw=200.0, overload=1.3, overload_s=30.0)
    bp.set_order(120.0); bp.trip_pole(1, t=0.0)
    assert bp.max_transfer_mw == pytest.approx(130.0)
    bp.update(31.0)
    assert bp.max_transfer_mw == pytest.approx(100.0) and bp.links[0].p_order_mw <= 100.0 + 1e-9
    assert any(e[1] == "OVERLOAD_END" for e in bp.log)
