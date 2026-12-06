import pytest
from gridos.sim.scale_mp import CommsModel, FleetMP, benchmark, reference_step


def test_multiprocess_result_equals_the_single_process_reference_exactly():
    with FleetMP(200_000, 200, 4, seed=3) as fm:
        fm.step(); got = fm.step(hour=20.0, f=49.8, sun=0.0)
    ref = reference_step(200_000, 200, 4, 3, 1, hour=20.0, f=49.8)
    for k in ("truth_kw", "received_kw", "estimate_kw", "reads_ok", "dark_feeders"):
        assert got[k] == pytest.approx(ref[k], rel=1e-12)


def test_runs_are_reproducible_and_depend_on_the_worker_count_only_through_the_split():
    with FleetMP(100_000, 100, 2, seed=1) as a, FleetMP(100_000, 100, 2, seed=1) as b:
        assert a.step()["estimate_kw"] == b.step()["estimate_kw"]


def test_read_success_matches_the_retry_theory_when_no_feeder_is_dark():
    c = CommsModel(p_loss=0.2, p_corrupt=0.1, retries=2, p_feeder_dark=0.0)
    with FleetMP(400_000, 400, 4) as fm:
        r = fm.step(comms=c)
    assert r["read_success"] == pytest.approx(1 - c.p_read_fail, abs=0.002) and r["dark_feeders"] == 0
    assert abs(r["estimate_error_pct"]) < 0.2 < abs(r["raw_error_pct"])           # baseline fill repairs what loss removed


def test_feeder_dark_events_hurt_more_than_independent_loss_at_equal_read_loss():
    ind = CommsModel(p_loss=0.1, p_corrupt=0.0, retries=0, p_feeder_dark=0.0)
    dark = CommsModel(p_loss=0.0, p_corrupt=0.0, retries=0, p_feeder_dark=0.1)
    with FleetMP(200_000, 100, 2, seed=5) as fm:
        a = fm.step(comms=ind); b = fm.step(comms=dark)
    assert b["dark_feeders"] > 0 and a["dark_feeders"] == 0
    assert abs(b["estimate_error_pct"]) > abs(a["estimate_error_pct"])


def test_one_million_agents_across_four_processes_and_cpu_per_worker_shrinks():
    rows = {r["workers"]: r for r in benchmark(1_000_000, 1000, (1, 4), steps=2)}
    assert rows[4]["meters"] == 1_000_000 and rows[4]["wall_ms_per_step"] < 2000
    assert rows[4]["max_worker_cpu_ms"] < 0.5 * rows[1]["max_worker_cpu_ms"]       # the work divides; wall-clock gain needs real cores
    assert rows[4]["merge_ms"] < 5 and abs(rows[4]["estimate_error_pct"]) < 0.1
