import json
import os
import tempfile
import numpy as np
import pytest
from gridos.l1_twin.gridspec_v2 import (adequacy_report, check_derating, fit_risk_model, load_area_spec, load_area_timeline)
from gridos.sim import adequacy_demo as A


def test_spec_is_loaded_validated_and_derating_means_a_30_percent_reduction():
    spec = load_area_spec()
    d = check_derating(spec)
    assert d["consistent"] and abs(d["implied_multiplier"] - 0.70) < 1e-6 and "not multiplied by 0.30" in d["meaning"]
    assert spec.derated_capacity_mw == 1820.0 and spec.total_capacity_mw == 2600.0
    bad = json.loads(open("src/gridos/data/area_grid_spec.json").read())
    bad["transmission_lines"][0]["derated_trip_limit_mw"] = 500
    p = os.path.join(tempfile.mkdtemp(), "b.json"); open(p, "w").write(json.dumps(bad))
    with pytest.raises(ValueError):
        load_area_spec(p)
    bad["transmission_lines"][0]["derated_trip_limit_mw"] = 300                    # not 0.7 x 400 -> flagged by the consistency check
    open(p, "w").write(json.dumps(bad))
    assert not check_derating(load_area_spec(p))["consistent"]


def test_data_shows_adequacy_not_line_overload():
    rep = adequacy_report()
    assert rep["max_line_pct"] < 100 and abs(rep["max_line_pct"] - 82.1) < 0.2     # no derated line limit is ever exceeded
    assert rep["insecure_at"] == [2.0] and rep["largest_unit_derated_mw"] == 140.0  # only the 2.0 s sample has < 1 unit of reserve
    assert abs(rep["rows"][4]["reserve_mw"] - 50.0) < 1e-6


def test_risk_score_calibration_tracks_the_users_column_and_reports_its_worst_miss():
    m = fit_risk_model(load_area_spec(), load_area_timeline())
    assert m["corr"] > 0.9 and m["mae"] < 0.1 and m["worst_miss"]["t"] == 2.5       # post-shed score stays elevated in the user's data


@pytest.fixture(scope="module")
def runs():
    return {"ramp": A.run(contingency=False), "none": A.run(), "gos": A.run(guard=True)}


def test_without_contingency_the_data_ramp_is_followed_without_shedding(runs):
    r = runs["ramp"]
    assert r["ufls_shed_mw"] == 0 and not r["blackout"] and r["nadir_hz"] > 49.0


def test_unit_loss_without_automation_triggers_blind_ufls(runs):
    r = runs["none"]
    assert r["ufls_shed_mw"] >= 300 and r["nadir_hz"] < 49.0 and any(e[1] == "UNIT_TRIP" for e in r["events"])


def test_grid_os_restores_n_minus_1_security_with_less_shedding_and_a_shallower_dip(runs):
    n, g = runs["none"], runs["gos"]
    assert g["ufls_shed_mw"] == 0 and g["guard_shed_mw"] < n["ufls_shed_mw"]
    assert g["nadir_hz"] > n["nadir_hz"] + 0.4
    assert g["critical_shed_mw"] == 0 and not g["gen_trips"] and not g["blackout"]
    assert g["guard"].steps[0][0] < 2.0                                              # acted BEFORE the unit was lost
    assert g["max_line_pct"] < 100 and n["max_line_pct"] < 100


def test_sensitivity_the_data_ramp_needs_a_fast_fleet():
    rows = A.sensitivity(lags=(5.0, 1.0))
    slow, fast = rows
    assert slow["ramp_alone_ufls_mw"] > 0 and fast["ramp_alone_ufls_mw"] == 0
    assert fast["grid_os_ufls_mw"] == 0 and fast["grid_os_guard_mw"] < fast["none_ufls_mw"]
