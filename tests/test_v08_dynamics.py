import numpy as np
import pytest
from gridos.l1_twin.hvdc_mtdc_dyn import DCDyn, MTDCDynamics
from gridos.l1_twin.machine import SMIB, GovParams, MachineParams, SatParams
from gridos.sim.machine_demo import governor_damping_sweep, governor_load_step, saturation_case
from gridos.sim.mtdc_dyn_demo import dc_cases, droop_mesh, radial_slack


def test_mtdc_dynamics_start_at_the_quasi_steady_point_and_stay_there():
    n = droop_mesh()
    m = MTDCDynamics(n)
    v0 = dict(n.v)
    m.run(0.3)
    assert max(abs(m.v[k] - v0[k]) for k in v0) < 1e-6


def test_mtdc_dynamics_converge_to_the_quasi_steady_solution_after_a_step():
    m = MTDCDynamics(droop_mesh())
    m.run(0.2); m.set_order("C", -300); m.run(2.5)
    q = m.quasi_steady()
    assert max(abs(m.v[k] - q["v"][k]) for k in q["v"]) < 1e-4
    assert max(abs(m.p_mw[k] - q["p_dc_mw"][k]) for k in q["v"]) < 0.5
    assert not m.blocked and m.log == []


def test_load_rejection_causes_a_transient_dc_overvoltage_whose_settling_scales_with_the_capacitor():
    r = dc_cases()["load_rejection"]
    peaks = [r[k]["v_peak_pu"] for k in r]
    assert all(1.02 < p < 1.12 for p in peaks)                                    # overshoot, but inside the 1.25 pu protection
    s = [r[k]["settle_s"] for k in r]
    assert s[0] < s[1] < s[2]                                                      # bigger capacitor -> slower DC-voltage settling
    assert all(r[k]["max_dev_from_quasi_steady_pu"] < 1e-4 for k in r)


def test_losing_the_voltage_slack_collapses_the_dc_grid_and_undervoltage_protection_blocks_the_loads():
    c = dc_cases()["slack_loss_radial"]
    assert c["blocked"] == ["B", "C"] and [e[1] for e in c["events"]] == ["TERMINAL_TRIP", "DC_UNDERVOLTAGE", "DC_UNDERVOLTAGE"]
    assert 0.5 < c["v_min_pu"] < 0.7                                              # tripped near the threshold, before total collapse


def test_cable_trip_in_the_mesh_is_survived_and_reroutes_power():
    c = dc_cases()["cable_trip_mesh"]
    assert c["blocked"] == [] and c["max_dev_from_quasi_steady_pu"] < 1e-4


def test_dc_overvoltage_protection_blocks_a_terminal():
    m = MTDCDynamics(droop_mesh(), DCDyn(v_ov_trip=1.02, t_ov_s=0.002))          # load rejection overshoots to ~1.05 pu: a tight setting trips
    m.run(0.2); m.set_order("C", -300); m.run(1.0)
    assert any(e[1] == "DC_OVERVOLTAGE" for e in m.log) and m.blocked


def test_capacitor_voltage_cannot_go_negative():
    m = MTDCDynamics(radial_slack()); m.run(0.1); m.trip_terminal("A"); m.run(1.0)
    assert min(m.result()["v_min"].values()) >= 0.0


# ---- machine: saturation + governor -------------------------------------------------------------------------
def test_saturation_needs_more_field_and_follows_the_two_point_fit():
    s = SatParams(enabled=True, s10=0.03, s12=0.4)
    assert s.se(1.0) == pytest.approx(0.03, abs=1e-9) and s.se(1.2) == pytest.approx(0.40, abs=1e-9) and s.se(0.5) == 0.0
    c = saturation_case()
    assert c["efd_sat"] > c["efd_no_sat"] and c["ceiling_margin_sat"] < c["ceiling_margin_no_sat"]


def test_saturated_machine_holds_its_operating_point():
    m = SMIB(sat=SatParams(enabled=True), gov=GovParams(enabled=True, t1=0.1, t2=0.5, t3=0.5))
    x0 = m.x.copy()
    for _ in range(2500):
        m.step(0.004)
    assert np.max(np.abs(m.x - x0)) < 1e-6


def test_saturation_reduces_the_field_headroom_for_a_voltage_support_demand():
    # same weak-grid case; with saturation the field needed for 1.10 pu terminal voltage hits the ceiling earlier
    def efd_for(sat: bool) -> float:
        m = SMIB(mp=MachineParams(p0=0.9, q0=0.3, xb=0.5), sat=SatParams(enabled=sat))
        return float(m.x[4])
    assert efd_for(True) > efd_for(False) * 1.03


def test_governor_off_changes_nothing_and_adds_no_states():
    a, b = SMIB(), SMIB(gov=GovParams(enabled=False), sat=SatParams(enabled=False))
    assert len(a.x) == len(b.x) == 8
    for _ in range(500):
        a.step(0.004); b.step(0.004)
    assert np.allclose(a.x, b.x)
    assert len(SMIB(gov=GovParams(enabled=True)).x) == 10


def test_governor_lag_and_reheater_set_the_damping_it_adds():
    r = governor_damping_sweep()
    none = r["none"]["damping_ratio"]
    fast = r["T1=0.05s,T2/T3=2/7"]["damping_ratio"]
    slow = r["T1=0.25s,T2/T3=2/7"]["damping_ratio"]
    nore = r["T1=0.15s,T2/T3=0.5/0.5"]["damping_ratio"]
    assert fast > none + 0.03 and fast > slow                                     # fast valve servo adds damping, slow one loses it
    assert nore > slow                                                             # no long reheater -> better phase at 1.3 Hz


def test_valve_rate_limit_and_reheater_set_the_turbine_response():
    steam = governor_load_step(GovParams(enabled=True, r=0.05, t1=0.15, t2=2.0, t3=7.0, rate_up=0.1), step=0.05)
    hydro_like = governor_load_step(GovParams(enabled=True, r=0.05, t1=0.1, t2=0.5, t3=0.5, rate_up=0.5), step=0.05)
    assert hydro_like["t90_s"] < steam["t90_s"] and steam["pm_end"] == pytest.approx(0.95, abs=0.02)
