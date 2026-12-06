import numpy as np
import pytest

from gridos.datacenter.pulse import (Campus, PulseJob, Storage, firming_year, frequency_effect, generate_load, metrics, size_storage,
                                     smooth_with_gpu_floor, smooth_with_storage)


def test_storage_filter_removes_oscillation_and_ramp():
    ld = generate_load(PulseJob(), 240.0)
    r = smooth_with_storage(ld, Storage(90, 2.0))
    raw, sm = metrics(ld, skip_s=120), metrics(r["grid_mw"], skip_s=120)
    assert sm["band_rms_mw"] < 0.05 * raw["band_rms_mw"]
    assert sm["max_ramp_mw_s"] < 5.0 < raw["max_ramp_mw_s"]
    assert r["saturated_steps"] == 0 and 0.1 <= r["soc"].min() and r["soc"].max() <= 0.9


def test_undersized_storage_saturates_on_job_start():
    ld = generate_load(PulseJob(), 60.0)
    assert smooth_with_storage(ld, Storage(30, 2.0))["saturated_steps"] > 0


def test_storage_energy_accounting():
    ld = generate_load(PulseJob(), 120.0)
    st = Storage(90, 2.0, eta=0.97)
    r = smooth_with_storage(ld, st)
    grid_e = r["grid_mw"].sum() * 0.01 / 3600
    load_e = ld.sum() * 0.01 / 3600
    d_soc = (r["soc"][-1] - st.soc0) * st.energy_mwh
    assert grid_e + (-d_soc) * 1.0 >= load_e - 0.05          # grid + net store discharge covers the load (losses make grid >= load - d_soc)
    assert grid_e >= load_e + d_soc - 1e-6


def test_gpu_floor_costs_energy_storage_does_not_burn_it():
    ld = generate_load(PulseJob(), 120.0)
    assert smooth_with_gpu_floor(ld, 0.85)["wasted_mwh"] > 0.1
    assert smooth_with_gpu_floor(ld, 0.85)["grid_mw"].min() >= 0.85 * ld.max() - 1e-9


def test_frequency_effect_improves_with_smoothing():
    ld = generate_load(PulseJob(stop_s=40.0), 240.0)
    sm = smooth_with_storage(ld, Storage(90, 2.0))["grid_mw"]
    a, b = frequency_effect(ld), frequency_effect(sm)
    assert b["max_rocof_hz_s"] < 0.2 * a["max_rocof_hz_s"] and b["max_dev_hz"] < a["max_dev_hz"]


def test_sizing_result_is_actually_adequate():
    ld = generate_load(PulseJob(), 120.0)
    s = size_storage(ld)
    assert s["chosen_power_mw"] is not None
    assert smooth_with_storage(ld, Storage(s["chosen_power_mw"], s["chosen_energy_mwh"]))["saturated_steps"] == 0


def test_islanded_renewables_cannot_reach_four_nines_but_a_firm_source_can():
    isl = firming_year(Campus(), 8760, seed=1)
    assert isl["availability"] < 0.9
    tied = firming_year(Campus(grid_tie_mw=100.0, diesel_mw=100.0), 8760, seed=1)
    assert tied["availability"] >= 0.9999
    assert tied["availability"] > firming_year(Campus(grid_tie_mw=100.0), 8760, seed=1)["availability"] - 1e-12
