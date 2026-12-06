import numpy as np
import pytest
from gridos.common.types import Priority
from gridos.l1_twin.gridspec import build_user_network, load_assumptions, load_grid_spec, load_timeline
from gridos.l4_ai.cascade_guard import classify_timeline
from gridos.sim.cascade_demo import compare_with_csv, run_cascade


@pytest.fixture(scope="module")
def none_run():
    return run_cascade("none")


@pytest.fixture(scope="module")
def edge_run():
    return run_cascade("edge")


def test_user_spec_is_validated_and_builds_a_solvable_network():
    spec = load_grid_spec()
    assert spec.base_mva == 100 and spec.exchange_step_s == 0.5 and spec.trip_pu == 1.25 and spec.trip_delay_s == 0.5
    assert [len(a["buses"]) for a in spec.areas] == [5, 5, 5] and len(spec.lines) == 4
    ug = build_user_network(spec, load_assumptions(), {1: 240.5, 2: 410.2, 3: 180.8}, derate=1.0)
    assert ug.net.n == 15 and set(ug.line_rows) == {"L1-6", "L2-7", "L6-11", "L10-15"}
    bad = dict(spec.raw); bad["transmission_lines"] = [dict(spec.raw["transmission_lines"][0], to_bus=99)]
    import json, tempfile, os
    p = os.path.join(tempfile.mkdtemp(), "bad.json"); open(p, "w").write(json.dumps(bad))
    with pytest.raises(ValueError):
        load_grid_spec(p)


def test_nameplate_limits_can_never_overload_at_these_loads():
    r = run_cascade("edge", derate=1.0)
    assert float(np.nanmax(r["max_loading"])) < 60 and not r["trips"] and not r["steps"][1:]


def test_normal_state_is_secure_before_the_contingency(edge_run):
    t = edge_run["t"]; i = int(np.argmin(abs(t - 1.7)))
    assert all(v[i] < 100 for v in edge_run["line_loading"].values())


def test_without_automation_line_a_then_line_b_trips_and_zone_blacks_out(none_run):
    trips = none_run["trips"]
    assert len(trips) == 1 and "2-7" in trips[0][2]                    # Line B takes over Line A's flow and trips
    assert trips[0][0] - 1.8 >= 0.5 - 1e-6                              # only after a full 0.5 s of overload (breaker delay)
    assert not none_run["areas"]["North_Industrial_Zone"] and none_run["lost_load_mw"] > 250


def test_with_grid_os_the_cascade_is_stopped_at_step_3(edge_run):
    r, g = edge_run, edge_run["guard"]
    assert [s["step"] for s in r["steps"][:3]] == [1, 2, 3]
    assert r["steps"][0]["name"] == "LINE_FAILURE" and r["steps"][1]["name"] == "NEIGHBOUR_LINE_OVERLOAD"
    assert r["steps"][2]["name"] == "AUTOMATION_LOAD_SHED" and g.stopped_at_step == 3
    assert g.t_act - g.t_detect <= 0.3 < 0.5                           # acted well inside the breaker delay
    assert not r["trips"] and r["lost_load_mw"] == 0 and all(r["areas"].values())
    i = int(np.argmin(abs(r["t"] - 3.0)))
    assert all(v[i] <= 100 for v in r["line_loading"].values() if np.isfinite(v[i]))
    assert all(abs(r[f"f:{n}"][-1] - 50) < 0.5 for n in r["names"])


def test_shedding_is_minimal_and_never_touches_critical_load(edge_run):
    g = edge_run["guard"]
    assert 0 < g.shed_mw <= 168 and all(b.priority != Priority.CRITICAL for _, b in g.shed)
    assert all(z == "North_Industrial_Zone" for z, _ in g.shed)


def test_hvdc_assist_avoids_any_load_shedding():
    r = run_cascade("edge", hvdc=True)
    assert r["steps"][2]["name"] == "AUTOMATION_HVDC" and not r["trips"] and r["guard"].shed_mw == 0


def test_central_automation_works_through_lossy_exchange_but_edge_does_not_need_comms():
    lossy = {"up": {"loss": 0.3, "dup": 0.2, "reorder": 0.2, "seed": 3}, "down": {"loss": 0.3, "seed": 5}}
    ok = run_cascade("central", comms=lossy)
    assert not ok["trips"] and ok["guard"].t_act - ok["guard"].t_detect < 0.5
    down = run_cascade("central", comms={"up": {"outages": [(0, 100)]}})
    assert down["trips"] and any(s["name"] == "NO_AUTOMATION" for s in down["steps"])
    assert not run_cascade("edge")["trips"]                          # edge guard is independent of comms


def test_user_csv_statuses_are_reproduced_exactly_by_the_classifier():
    rows = load_timeline()
    assert classify_timeline(rows) == [r["status"] for r in rows]


def test_simulated_timeline_follows_the_same_status_sequence_as_the_csv(edge_run):
    cmp = compare_with_csv(edge_run)
    assert cmp["same_sequence"], cmp


def test_loads_are_restored_after_line_a_returns():
    r = run_cascade("edge", duration_s=40, restore_line_at=10.0)
    assert any(s["name"] == "RESTORE" for s in r["steps"])
    assert abs(r["nominal:North_Industrial_Zone"][-1] - 280.0) < 1.0


def test_sensitivity_sweep_reports_exact_critical_derate_and_guard_always_holds():
    from gridos.sim.cascade_demo import cascade_sensitivity
    rows = cascade_sensitivity(derates=(1.0, 0.4, 0.3), gen_area1=(90.0, 40.0))
    a, b = rows
    assert abs(a["critical_derate"] - 0.347) < 0.01 and b["critical_derate"] > a["critical_derate"]   # less local generation -> easier to cascade
    for row in rows:
        for c in row["cases"]:
            assert c["trips_with_grid_os"] == 0                                    # GRID-OS holds in every assumption set
            assert c["cascade_without_automation"] == (c["derate"] < row["critical_derate"] - 1e-9)


def test_the_users_stated_30_percent_derating_is_a_x070_multiplier_and_does_not_cascade_the_first_grid():
    r = run_cascade("none", derate=0.70, duration_s=5.0)       # 30 % reduction, as in the user's newer file
    assert not r["trips"] and float(np.nanmax(r["max_loading"])) < 100
    assert run_cascade("none", derate=0.30, duration_s=5.0)["trips"]      # the harsher x0.30 multiplier used for the demo
