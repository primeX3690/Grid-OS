import pytest
from gridos.sim import area_sweeps as S
from gridos.sim import adequacy_demo as AD


def test_parameter_sweep_baseline_row_reproduces_the_known_case():
    r = S.parameter_sweep(ramps=(50.0,), unit_sizes=(200.0,), xs=(0.03,))
    b = r["ramp_mw_s"][0]
    assert b["no_automation"]["ufls_mw"] == 354 and abs(b["no_automation"]["nadir_hz"] - 48.927) < 0.01       # same as README row
    assert b["grid_os"]["unserved_end_mw"] < b["no_automation"]["unserved_end_mw"] and b["grid_os"]["shed_total_mw"] < b["no_automation"]["shed_total_mw"]


def test_parameter_sweep_directions():
    r = S.parameter_sweep(ramps=(10.0, 200.0), unit_sizes=(100.0, 400.0), xs=(0.01, 0.2))
    slow, fast = r["ramp_mw_s"]
    assert slow["no_automation"]["shed_total_mw"] >= fast["no_automation"]["shed_total_mw"]       # slower fleet never sheds less
    small, big = r["unit_size_mw"]
    assert big["no_automation"]["shed_total_mw"] >= small["no_automation"]["shed_total_mw"]       # bigger single unit = bigger loss
    # the guard is preventive: with small units the governors alone absorb the loss and the guard costs MW. It is reported, not hidden.
    assert set(r["unit_size_mw_grid_os_worse_at"]) == {100.0}                      # v0.7 was worse at 100 and 400 MW units; the v0.8 guard (feeders, no N-1-1) only still costs MW with 100 MW units
    assert all(x["grid_os"]["nadir_hz"] >= x["no_automation"]["nadir_hz"] for x in r["unit_size_mw"])   # ... but the frequency is always held better


def test_contingency_sweep_covers_every_unit_area_and_time():
    r = S.contingency_sweep(times=(1.0, 2.5), include_area_loss=True)
    spec_units = {(x["area"], x["unit"]) for x in r["rows"]}
    assert len(spec_units) == 4 + 6 + 3 + 3                          # 13 units + 3 whole-area losses
    assert {x["time_s"] for x in r["rows"]} == {1.0, 2.5}
    assert r["n_cases"] == len(r["rows"]) * 2
    assert set(r["worst_single_unit_by_area"]) == {"North_Industrial_Zone", "Central_Commercial_Hub", "South_Residential_Grid"}
    whole = [x for x in r["rows"] if x["unit"].endswith("ALL")]
    assert all(x["no_automation"]["blackout"] for x in whole)                      # losing all generation of an area blacks it out
    assert all(x["no_automation"]["unserved_end_mw"] > 100 for x in whole)         # ... and the blackout is counted as unserved load
    assert r["grid_os_better_than_none"] > 0 and isinstance(r["grid_os_worse_than_none"], list)
    assert r["worst5"][0]["unit"].endswith("ALL")                                  # an area-wide loss is the worst contingency


def test_unit_selection_by_name_and_index_is_equivalent():
    a = AD.run(cont_override={"area": 1, "unit": 2, "time_s": 1.0}, duration_s=6.0)
    b = AD.run(cont_override={"area": 1, "unit": "North_Industrial_Zone-u2", "time_s": 1.0}, duration_s=6.0)
    assert a["events"][0] == b["events"][0] and abs(a["nadir_hz"] - b["nadir_hz"]) < 1e-9


def test_combined_risk_score_is_labelled_as_hypothesis_and_reports_out_of_sample_evidence():
    r = S.combined_risk_score(n_perm=40)
    assert r["hypothesis"] is True and r["samples"] == 7
    assert r["B_util_plus_line"]["miss_at_2.5s"] < r["A_util_only"]["miss_at_2.5s"]               # in-sample: the miss is fixed ...
    assert r["B_util_plus_line"]["loo_miss_at_2.5s"] > 0.2                                        # ... but not predicted when t=2.5 is held out
    assert 0.0 < r["permutation_p"] <= 1.0


def test_guard_v08_sheds_far_less_than_v07_and_is_rarely_worse_than_doing_nothing():
    r = S.guard_policy_study(times=(1.0, 2.5, 6.0))
    v7, v8, none = r["v07"], r["v08"], r["none"]
    assert v8["worse_than_none_end_state"] < v7["worse_than_none_end_state"] and v8["worse_than_none_end_state"] <= 1
    assert v8["excess_unserved_mw_where_worse"] < 0.05 * max(v7["excess_unserved_mw_where_worse"], 1)
    assert v8["mean_shed_total_mw"] < 0.5 * v7["mean_shed_total_mw"] and v8["mean_unserved_end_mw"] < none["mean_unserved_end_mw"]
    assert v8["mean_unserved_mws"] < none["mean_unserved_mws"]                                  # also in time-integrated unserved load
    assert v8["new_blackouts"] == 0 and v8["critical_shed_cases"] == 0
    assert v8["min_nadir_single_unit_hz"] >= 49.0 - 1e-9 > none["min_nadir_single_unit_hz"]      # the saving costs frequency margin vs v0.7, but never reaches the first UFLS stage
    assert v7["min_nadir_single_unit_hz"] > v8["min_nadir_single_unit_hz"]                      # reported, not hidden
    assert v8["ufls_cases"] < none["ufls_cases"] and v7["ufls_cases"] == 0


def test_guard_feeder_split_keeps_the_demand_replay_consistent():
    from gridos.sim import adequacy_demo as AD
    r = AD.run(guard=True, contingency=False, duration_s=4.0)
    names = [b.name for a in r["areas"].values() for b in a.loads]
    assert any("#" in n for n in names) and len(names) > 15
    base = AD.run(guard=True, contingency=False, duration_s=4.0, ass_overrides={"guard_policy": "v07"})
    tot = lambda rr: sum(b.p_mw for a in rr["areas"].values() for b in a.loads)
    assert tot(r) == pytest.approx(tot(base), rel=1e-9)                                         # splitting a block into feeders does not change the demand
