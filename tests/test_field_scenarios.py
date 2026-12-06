import pytest

from gridos.sim.cli import _summary
from gridos.sim.field_demos import V11


@pytest.mark.parametrize("name", V11)
def test_every_field_scenario_runs(name):
    r = _summary(name)
    assert isinstance(r, dict) and r


def test_key_claims_in_the_field_scenarios_hold():
    b = _summary("layer-bus")
    assert b["edges"]["L1->L3"] == "rejected" and b["fault_bypass_ms_L2_L3_L5_stalled"] < 50
    z = _summary("did-zkp")
    assert z["schnorr_valid"] and not z["replayed_to_other_verifier"] and z["one_of_8_valid"] and z["credential_after_revocation"] == "revoked"
    m = _summary("meter-tamper")
    assert m["stored_records_failing_before_edit"] == 0 and m["stored_records_failing_after_insider_edit"] == 1 and m["disconnect_hospital"][0] is False
    d = _summary("differential-grid")["detection"]
    assert d["theft_0.0_kwh_per_15min_on_feeder1"] == [] and d["theft_8.0_kwh_per_15min_on_feeder1"][0][0] == "feeder1"
    p = _summary("phase-reactive")
    assert p["phase"]["unbalance_after_pct"] < 5 and p["no_phase_selector_hardware"]["moves"] == [] and p["capacitor_bank"]["pf_over_time"][-1] >= 0.97
    s = _summary("preemptive-solar")
    assert abs(s["reactive"]["curtailed_mwh"] - s["forecast_perfect"]["curtailed_mwh"]) < 5 and s["forecast_perfect"]["unserved_mwh"] < s["reactive"]["unserved_mwh"]
    h = _summary("hydro-sinks")
    assert h["power_at_100s_mw"] == 0.0 and h["gen_to_pump_seconds_fixed_speed"] >= 300 and h["baseload_1000MW_export_trip_300MW"]["command_to_reactor"] is None
    e = _summary("ev-shaping")
    assert e["coordinated"]["periods_over_limit"] == 0 and e["coordinated"]["unmet_kwh"] == 0 and e["uncoordinated"]["periods_over_limit"] > 0
    t = _summary("thermal-routing")
    assert t["hot_noon"]["usable_mw_A_B"] < t["cool_night"]["usable_mw_A_B"] and t["hot_noon"]["via_C_mw"] > 100
