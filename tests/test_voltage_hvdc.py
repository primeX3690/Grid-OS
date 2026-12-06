import numpy as np
import pytest
from gridos.l1_twin.hvdc import HVDCLink
from gridos.l1_twin.powerflow import Network, ac_power_flow, ac_power_flow_vdep, TAP
from gridos.l4_ai.voltage import OLTC, ShuntBank, auto_oltc
from gridos.sim.scenarios import hvdc_support, voltage_demo


def test_oltc_deadband_delays_and_direction():
    net = Network.from_json("ieee30")
    k = int(np.where(net.branch[:, TAP] != 0)[0][0])
    o = OLTC(k, int(net.branch[k, 1]), vref=1.0, band=0.015, first_delay_s=10, next_delay_s=2)
    t0 = net.branch[k, TAP]
    for i in range(100):                                   # inside the band: nothing happens
        o.update(i * 0.1, 0.1, 1.005, net)
    assert net.branch[k, TAP] == t0
    for i in range(100):                                   # low voltage for 10 s -> one step toward LOWER tap ratio
        o.update(10 + i * 0.1, 0.1, 0.95, net)
    assert len(o.moves) >= 1 and net.branch[k, TAP] < t0 and abs(o.moves[0][0] - 20.0) < 0.3


def test_shunt_switching_and_limits():
    net = Network.from_json("ieee30"); s = ShuntBank(5, 10.0, 2, v_on=0.96, v_off=1.04, delay_s=3)
    b0 = net.bus[4, 5]
    for i in range(300):
        s.update(i * 0.1, 0.1, 0.9, net, 4)
    assert s.steps_on == 2 and net.bus[4, 5] == b0 + 20
    for i in range(300):
        s.update(30 + i * 0.1, 0.1, 1.08, net, 4)
    assert s.steps_on == 0 and net.bus[4, 5] == b0


def test_voltage_dependent_loads_self_relieve_low_voltage():
    net = Network.from_json("ieee30").scale_load(1.4)
    fixed, vdep = ac_power_flow(net), ac_power_flow_vdep(net, ep=1.0, eq=2.0)
    assert vdep.min_vm > fixed.min_vm + 0.003                       # loads shrink where voltage sags (and grow where V>1)
    served = float((net.bus[:, 2] * vdep.vm ** 1.0).sum())
    assert abs(served - net.bus[:, 2].sum()) > 0.5 and vdep.converged


def test_voltage_control_prevents_collapse_and_avr_limits_are_reported():
    off, on = voltage_demo(False), voltage_demo(True)
    assert np.nanmin(off["min_vm"]) < 0.8                                   # heavy load without control: near collapse
    assert np.nanmin(on["min_vm"]) > 0.88 and on["min_vm"][-1] > off["min_vm"][-1] + 0.15
    assert on["vc"].tap_moves > 0 and sum(len(s.switchings) for s in on["vc"].shunts) > 0
    assert any(e[1] == "AVR_LIMIT" for e in on["events"]) and any(e[1] == "TAP" for e in on["events"])
    assert len(auto_oltc(Network.from_json("ieee30"), np.ones(30))) >= 1


def test_hvdc_loss_accounting_and_sign_conventions():
    L = HVDCLink("x", "A", "B", loss_fixed_mw=1.0, loss_frac=0.01)
    f, t = L.injections(100.0)
    assert f == -100.0 and t == pytest.approx(100 - 2.0) and f + t == pytest.approx(-L.loss_mw(100.0))
    f, t = L.injections(-100.0)
    assert t == -100.0 and f == pytest.approx(98.0)
    assert L.loss_mw(0.0) == 0.0


@pytest.mark.parametrize("f_b", [50.0, 60.0])
def test_hvdc_frequency_support_helps_weak_area_and_works_across_50_60hz(f_b):
    const = hvdc_support("CONST_P", f_nom_b=f_b)
    sup = hvdc_support("FREQ_SUPPORT", f_nom_b=f_b)
    assert sup["nadir_B_pu"] > const["nadir_B_pu"] + 0.0015           # smaller dip in the weak area
    assert sup["nadir_A_pu"] < const["nadir_A_pu"]                    # the exporting area shares the burden
    assert sup["p_max_mw"] <= 120.0 and const["p_max_mw"] == pytest.approx(40.0)


def test_emergency_power_control_engages_and_is_logged():
    r = hvdc_support("CONST_P", emergency=True)
    assert r["log"] and r["log"][0][1] == "EPC" and r["p_max_mw"] == pytest.approx(120.0)
    assert r["nadir_B_pu"] > hvdc_support("CONST_P")["nadir_B_pu"]


def test_hvdc_in_network_solve_relieves_a_parallel_ac_line():
    from gridos.sim.cascade_demo import build
    sim, ug, _, _, _ = build(guard="none", hvdc=True)
    grid = sim.grid
    row = ug.line_rows["L2-7"]
    base = grid.preview_loading(hvdc_p={"DC-7-2": 0.0})[row]
    with_dc = grid.preview_loading(hvdc_p={"DC-7-2": 60.0})[row]
    assert with_dc < base                                              # DC path in parallel carries part of the transfer
