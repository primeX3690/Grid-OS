import pytest

from gridos.sim.central_demos import V12
from gridos.sim.cli import _summary


@pytest.mark.parametrize("name", V12)
def test_every_central_scenario_runs(name):
    r = _summary(name)
    assert isinstance(r, dict) and r


def test_key_claims_hold():
    c = _summary("central-core")
    assert c["centralisable_actions_by_link"]["line_protection_trip"] == [] and "cellular_4g" in c["centralisable_actions_by_link"]["feeder_reconfiguration"]
    share = c["ten_thousand_in_8500_seen"]["technical_loss_pct_by_feeder_resistance_at_10MW_11kV"]
    assert share["R=0.5ohm"] < 8 < 12 < share["R=1.5ohm"] and share["R=3.0ohm"] > 15
    f = _summary("feeder-reconfig")
    assert f["loss_reduction_pct"] > 5 and not f["no_remote_tie_switch"]["improved"] and f["switching_make_before_break"]["momentary_outage"] is False
    d = _summary("dc-availability")["availability"]
    assert d["N+1"]["downtime_min_per_year"] > 5.26 > d["2N"]["downtime_min_per_year"]
    p = _summary("pv-storm")["storage_cases"]
    assert p["70MW_8MWh"]["max_ramp_mw_min_after"] <= 25.0 + 1e-6 and p["70MW_1MWh"]["max_ramp_mw_min_after"] > 500
    assert _summary("microgrid-islanding")["no_bess"]["survived"] is False and _summary("microgrid-islanding")["planned"]["survived"]
    assert _summary("resync-pll")["case_island_slow"]["closed"]
    assert _summary("p2p-trading")["paid_equals_received"]
    fd = _summary("fdi-attack")
    assert fd["stealth_attack"]["residual_alarm"] is False and fd["stealth_attack"]["pmu_crosscheck_suspect"] is True
    assert fd["agc_bias_0.35Hz_one_of_three_sensors"]["attack, no filter"]["f_end_hz"] < fd["agc_bias_0.35Hz_one_of_three_sensors"]["clean"]["f_end_hz"]
