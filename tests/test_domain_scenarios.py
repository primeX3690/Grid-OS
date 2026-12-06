import pytest

from gridos.sim.cli import _summary
from gridos.sim.domain_demos import V10


@pytest.mark.parametrize("name", V10)
def test_every_domain_scenario_runs(name):
    r = _summary(name)
    assert isinstance(r, dict) and r


def test_key_claims_in_the_scenarios_hold():
    z = _summary("zero-trust")
    assert z["forged_command_allowed"] is False and z["replay_first_second"] == [True, False] and z["decision_log_chain_ok"]
    h = _summary("ha-failover")
    assert h["failover_time_s"] <= 4.0 and h["stale_leader_commands_rejected"] > 0 and h["alarms_lost"] == 0
    d = _summary("dnp3")
    assert d["crc16_dnp_check_value"] == "0xea82" and d["select_then_operate_status"] == [0, 0] and d["operate_without_select_status"] == 2
    e = _summary("edge-tsdb")
    assert e["edge"]["anomaly_samples_delivered_raw"] == e["edge"]["anomaly_samples"] and e["edge"]["reduction_x"] > 100
    f = _summary("dc-firming")
    assert f["islanded_solar+wind+4h_bess"]["availability"] < 0.9 and f["grid_tie_100MW_plus_diesel"]["unserved_h"] == 0
