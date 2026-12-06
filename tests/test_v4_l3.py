"""V4 layer 3: cell partitioning, router contracts, physics-constrained HVDC scheduling."""
import copy

import numpy as np
import pytest

from gridos.l1_twin.powerflow import BR_STATUS, F_BUS, PD, T_BUS, Network, _idx, ac_power_flow, dc_power_flow, islands
from gridos.l3_packets.cells import (Contract, Interconnector, hvac_check, partition_cells, ptdf_injection, schedule_hvdc)


def _scenario(cap=60.0, contract=None):
    base = Network.from_json("ieee30")
    cells = partition_cells(base, 3)
    ix = _idx(base)
    net = copy.deepcopy(base)
    links = []
    for j in (38, 34):
        net.branch[j, BR_STATUS] = 0                                   # these two ties become HVDC links
        links.append(Interconnector(f"HVDC-{j}", "HVDC", ix[int(base.branch[j, F_BUS])], ix[int(base.branch[j, T_BUS])], cap_mw=cap, contract=contract))
    pf = ac_power_flow(net)
    S = np.maximum(np.hypot(pf.p_from, pf.q_from), np.hypot(pf.p_to, pf.q_to))
    limits = np.maximum(1.15 * S, 15.0) * (net.branch[:, BR_STATUS] > 0)
    price = {b: (30.0 if b in cells[0].buses else 60.0) for b in range(net.n)}
    return net, cells, links, limits, price


def test_cells_partition_the_network_and_each_has_a_generator_or_is_a_load_pocket():
    net = Network.from_json("ieee30")
    cells = partition_cells(net, 3)
    all_buses = sorted(b for c in cells for b in c.buses)
    assert all_buses == list(range(net.n))                              # every bus in exactly one cell
    assert abs(sum(c.net_mw for c in cells) - (sum(c.gen_mw for c in cells) - sum(c.load_mw for c in cells))) < 1e-9
    ties = sorted({j for c in cells for j in c.ties})
    ix = _idx(net)
    cell_of = {b: c.id for c in cells for b in c.buses}
    for j, br in enumerate(net.branch):
        crossing = cell_of[ix[int(br[F_BUS])]] != cell_of[ix[int(br[T_BUS])]]
        assert (j in ties) == crossing


def test_ptdf_matches_a_direct_dc_power_flow_of_the_modified_case():
    net, cells, links, limits, price = _scenario()
    l = links[0]
    _, f0 = dc_power_flow(net)
    shifted = copy.deepcopy(net)
    shifted.bus[l.from_bus, PD] += 10.0
    shifted.bus[l.to_bus, PD] -= 10.0 * (1 - l.loss_frac)
    _, f1 = dc_power_flow(shifted)
    np.testing.assert_allclose(f0 + 10.0 * ptdf_injection(net, l.from_bus, l.to_bus, l.loss_frac), f1, atol=1e-6)


def test_hvac_ties_cannot_be_scheduled():
    net, cells, links, limits, price = _scenario()
    with pytest.raises(ValueError, match="HVAC"):
        schedule_hvdc(net, [Interconnector("AC-1", "HVAC", 1, 2, 50.0, branch=3)], limits, price)
    assert "overloads_mw" in hvac_check(net, limits)


def test_schedule_respects_thermal_limits_contracts_and_is_confirmed_by_ac_power_flow():
    net, cells, links, limits, price = _scenario()
    s = schedule_hvdc(net, links, limits, price)
    assert s.feasible and s.binding                                     # a thermal limit is what stops the transfer
    assert sum(abs(v) for v in s.setpoints_mw.values()) > 20.0
    assert s.setpoints_mw["HVDC-38"] > 0                               # energy flows from the cheap cell to the expensive ones
    assert s.ac["converged"] and s.ac["max_branch_loading"] <= 1.0011   # the referee agrees (after refinement)
    assert 0.94 <= s.ac["min_vm"] and s.ac["max_vm"] <= 1.1
    zero = schedule_hvdc(net, links, limits, {b: 40.0 for b in range(net.n)})      # no price difference: nothing worth moving
    assert all(abs(v) < 1e-6 for v in zero.setpoints_mw.values())
    assert s.objective_eur_per_h > 0


def test_contract_windows_and_caps_are_enforced():
    contracts = {"C1": Contract("C1", 0, 1, 25.0, start=100.0, end=200.0, firm=True, price_eur_per_mwh=42.0)}
    net, cells, links, limits, price = _scenario(contract="C1")
    inside = schedule_hvdc(net, links, limits, price, contracts, t=150.0)
    assert inside.feasible and all(abs(v) <= 25.0 + 1e-6 for v in inside.setpoints_mw.values())
    outside = schedule_hvdc(net, links, limits, price, contracts, t=250.0)
    assert outside.feasible and all(abs(v) < 1e-9 for v in outside.setpoints_mw.values())        # no valid contract: the link is unusable
    assert schedule_hvdc(net, links, limits, price, {}, t=150.0).setpoints_mw == {l.id: 0.0 for l in links}


def test_infeasible_network_state_is_reported_not_papered_over():
    net, cells, links, limits, price = _scenario()
    tight = limits.copy()
    tight[tight > 0] *= 0.3                                             # AC network already beyond its limits at zero HVDC transfer
    s = schedule_hvdc(net, links, tight, price)
    assert not s.feasible and s.binding and "thermal" in s.reason
