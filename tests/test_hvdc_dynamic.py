import numpy as np
import pytest
from gridos.l1_twin.hvdc_dynamic import DCLineModel
from gridos.sim.scenarios import hvdc_dc_transients, hvdc_support


@pytest.fixture(scope="module")
def cases():
    return hvdc_dc_transients()


def test_power_step_settles_with_small_overshoot_and_tight_dc_voltage(cases):
    c = cases["power_step"]
    assert 96.0 < c["p_b"][-1] < 100.0                                  # 100 MW order minus converter + cable losses
    assert c["p_b"].max() < 1.05 * c["p_b"][-1]                         # overshoot < 5 %
    assert 0.97 < c["v_b"].min() and c["v_b"].max() < 1.03
    t90 = c["t"][np.argmax(c["p_b"] > 0.9 * c["p_b"][-1])] - 0.3
    assert 0.0 < t90 < 0.4                                              # ramp-limited response


def test_energy_balance_losses_are_positive_and_efficiency_is_realistic():
    m = DCLineModel(); eff_in = eff_out = 0.0
    for _ in range(300):
        pa, pb = m.step(0.01, 100.0)
    for _ in range(100):
        pa, pb = m.step(0.01, 100.0)
        eff_in += pa; eff_out += pb
    assert 0.975 < eff_out / eff_in < 0.995                              # two converters + cable
    assert eff_in > eff_out


def test_ac_voltage_dip_is_ridden_through_without_blocking(cases):
    c = cases["ac_dip"]
    assert c["v_a"].max() < 1.30 and not c["log"]                       # runback keeps Vdc below the block level
    assert c["p_b"][(c["t"] > 1.0) & (c["t"] < 1.2)].min() < 85.0       # power capability follows the AC voltage
    assert abs(c["p_b"][-1] - 98.9) < 1.5                               # full recovery


def test_dc_fault_blocks_in_milliseconds_and_restarts_after_dwell(cases):
    c = cases["dc_fault"]
    names = [e[1] for e in c["log"]]
    assert names == ["DC_FAULT", "BLOCK", "FAULT_CLEARED", "DEBLOCK"]
    assert c["log"][1][0] - c["log"][0][0] < 0.005                      # blocked within 5 ms
    assert c["p_b"][np.argmin(abs(c["t"] - 1.03))] == 0.0
    assert c["p_b"][np.argmin(abs(c["t"] - 1.12))] == 0.0               # dwell
    assert c["p_b"][np.argmin(abs(c["t"] - 2.5))] > 95.0                # restored
    assert c["p_b"].min() >= -120.0 - 1e-9                              # recharge inrush limited to the converter rating


def test_flow_reversal_is_smooth(cases):
    c = cases["reversal"]
    assert c["p_b"][np.argmin(abs(c["t"] - 0.9))] > 95 and c["p_b"][-1] < -95
    assert 0.98 < c["v_b"].min() and c["v_b"].max() < 1.02


def test_dc_transient_in_the_frequency_twin():
    quasi = hvdc_support("FREQ_SUPPORT")
    dyn = hvdc_support("FREQ_SUPPORT", dynamic=True)
    assert abs(dyn["nadir_B_hz"] - quasi["nadir_B_hz"]) < 0.05           # same support when nothing goes wrong
    fault = hvdc_support("FREQ_SUPPORT", dynamic=True, dc_fault=(5.6, 5.65))
    assert fault["p_during_fault_mw"] == 0.0 and fault["nadir_B_hz"] < dyn["nadir_B_hz"] - 0.05
    assert any(e[1] == "DC_FAULT" for e in fault["log"]) and any(e[1] == "DEBLOCK" for e in fault["log"])
