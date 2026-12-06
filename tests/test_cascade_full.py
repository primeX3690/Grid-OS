import numpy as np
import pytest
from gridos.l1_twin.cascade import Cascade, CascadeConfig
from gridos.l1_twin.powerflow import Network, n_minus_1
from gridos.sim.cascade_study import study


@pytest.fixture(scope="module")
def net118():
    return Network.from_json("ieee118").with_derived_ratings(1.3)


def test_no_disturbance_means_no_events(net118):
    r = Cascade(net118).run()
    assert r.events == [] and r.lost_load_mw == 0.0


def test_secure_outage_does_not_cascade(net118):
    sec = [x["branch"] for x in n_minus_1(net118, overload_pct=100.0) if x["status"] == "secure"][0]
    r = Cascade(net118).run(line_outages=(sec,))
    assert r.depth == 0 and r.lost_load_mw == 0.0 and len(r.events) == 1


def test_line_outage_cascades_without_guard_and_is_stopped_by_it(net118):
    a = Cascade(net118).run(line_outages=(5,))
    b = Cascade(net118, CascadeConfig(guard=True)).run(line_outages=(5,))
    assert len(a.tripped_lines) >= 10 and a.lost_load_mw > 1000
    assert len(b.tripped_lines) == 0 and 0 < b.guard_shed_mw < 100 and b.lost_load_mw == pytest.approx(b.guard_shed_mw)   # the only loss is the deliberate shed


def test_every_event_has_a_cause_that_precedes_it_and_roots_at_the_initiating_event(net118):
    r = Cascade(net118).run(line_outages=(5,))
    for e in r.events[1:]:
        assert e["cause"] is not None and e["cause"] < e["i"]
        c = e
        while c["cause"] is not None:
            c = r.events[c["cause"]]
        assert c["kind"] == "INITIATING"
    assert [e["t"] for e in r.events] == sorted(e["t"] for e in r.events)          # time never runs backwards


def test_generator_trip_overloads_lines_and_the_cause_chain_says_so(net118):
    c0 = Cascade(net118)
    g = int(np.argsort(-c0.pg)[1])                                                    # second-largest unit (514 MW)
    r = Cascade(net118).run(gen_outages=(g,))
    assert r.events[0]["kind"] == "INITIATING" and "generator" in r.events[0]["detail"]
    assert len(r.tripped_lines) >= 5                                                  # a generator loss alone trips lines through redistribution
    first = next(e for e in r.events if e["kind"] == "LINE_TRIP")
    assert first["cause"] == 0 and first["loading"] > 100.0


def test_accounting_is_consistent(net118):
    r = Cascade(net118).run(line_outages=(5,))
    assert r.initial_load_mw == pytest.approx(4242.0) and r.served_load_mw + r.lost_load_mw == pytest.approx(r.initial_load_mw)
    assert 0 <= r.served_load_mw <= r.initial_load_mw and set(r.blackout_buses) <= set(int(b) for b in net118.bus[:, 0])
    assert len(set(r.tripped_lines)) == len(r.tripped_lines)                          # a line trips once


def test_looser_ratings_cascade_less():
    tight = Network.from_json("ieee30").with_derived_ratings(1.15)
    loose = Network.from_json("ieee30").with_derived_ratings(2.5)
    a = study("ieee30", 1.15, 1.0, n_lines=41, n_gens=0)
    b = study("ieee30", 2.5, 1.0, n_lines=41, n_gens=0)
    assert b["mean_lost_mw"] <= a["mean_lost_mw"] and b["cascading"] <= a["cascading"]


def test_study_reports_where_the_guard_helps_and_where_it_does_not():
    s = study("ieee118", 1.3, 1.0, n_lines=12, n_gens=3)
    assert s["cases"] == 15 and s["guard_better"] >= 1 and "guard_worse" in s
