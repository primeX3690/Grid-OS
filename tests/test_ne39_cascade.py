import pytest
from gridos.sim import ne39_cascade as N


@pytest.fixture(scope="module")
def sized():
    return N.study("sized")


def test_sized_ratings_never_cascade_and_lost_load_is_topology_or_unit_loss(sized):
    assert sized["cases"] == 56 and sized["cascading_without_guard"] == 0 and sized["cascading_with_guard"] == 0
    lines = [r for r in sized["rows"] if r["kind"] == "line"]
    assert max(r["lost_mw"] for r in lines) <= 700 and all(r["trips"] == 0 for r in sized["rows"])
    assert sized["worst_lost_mw"] == 800                                                         # losing the 1000 MW unit at peak: the survivors cannot cover it
    assert sized["guard_better"] == 0 and sized["guard_worse"] == 0                              # nothing for the guard to do


def test_derived_ratings_without_n1_headroom_cascade_in_most_events_and_the_guard_does_not_fix_it():
    d = N.study("derived")
    assert d["cascading_without_guard"] >= 40 and d["mean_lost_mw"] > 1000 and d["worst_lost_mw"] > 5000
    assert d["cascading_with_guard"] >= 40 and d["guard_worse"] > 0                              # honest: the guard is not a substitute for ratings with N-1 headroom


def test_derating_stress_is_survived_at_75_percent_and_cascades_at_60_percent():
    assert N.study("derated", derate=0.75, gens=False)["cascading_without_guard"] == 0
    s = N.study("derated", derate=0.60, gens=False)
    assert 5 <= s["cascading_without_guard"] <= 20 and s["mean_lost_mw"] > N.study("sized", gens=False)["mean_lost_mw"]
