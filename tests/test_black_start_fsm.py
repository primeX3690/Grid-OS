from dataclasses import replace

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from gridos.common.types import GenKind, Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Battery, Generator, LoadBlock
from gridos.l4_ai.black_start import BlackStartOrchestrator
from gridos.l4_ai.black_start_fsm import Params, check_trace, is_adequate, is_adequate_handover_first, model_check
from gridos.sim.scenarios import build_demo_area


def mk(loads, extra=()):
    a = Area("x")
    a.generators = [Generator("hydro", GenKind.HYDRO, 60, p_min=5, inertia_h=3.0, droop_r=0.05, tg=4, black_start_capable=True, startup_time_s=60, ramp_mw_s=3)]
    for j, (pm, su) in enumerate(extra):
        a.generators.append(Generator(f"g{j}", GenKind.GAS, pm, p_min=10, inertia_h=4.0, droop_r=0.05, tg=6, startup_time_s=su, ramp_mw_s=2))
    a.batteries = [Battery("b", e_cap_mwh=100, p_max=40, soc=0.7)]
    a.loads = [LoadBlock(f"l{i}", p, pr) for i, (p, pr) in enumerate(loads)]
    return a


def test_demo_area_model_is_safe_deadlock_free_and_always_able_to_complete():
    p = Params.from_area(build_demo_area())
    r = model_check(p)
    assert r.states > 1000 and r.safe and not r.stalled and not r.stuck and r.complete_reachable
    assert r.shortest_to_complete[-1] == "COMPLETE" and r.shortest_to_complete.count("PICKUP") == 13


def test_v06_guards_allow_pickup_during_handover_and_violate_the_cover_invariant():
    r = model_check(replace(Params.from_area(build_demo_area()), freeze_pickup_in_handover=False, handover_first=False))
    assert not r.safe
    assert model_check(replace(Params.from_area(build_demo_area()), freeze_pickup_in_handover=False)).safe        # handover-first alone already makes the v0.6 race harmless
    v, trace = r.violations[0]
    assert v.startswith("I1") and "HANDOVER_START" in trace
    assert "PICKUP" in trace[trace.index("HANDOVER_START"):trace.index("HANDOVER_END")]       # the race, as a concrete counterexample


@pytest.mark.parametrize("mut,inv", [({"cover": 1.6}, "I1"), ({"handover_sync_ratio": 0.0}, "I3"), ({"ren_frac": 0.95}, "T1")])
def test_the_checker_catches_seeded_guard_bugs(mut, inv):
    r = model_check(replace(Params.from_area(build_demo_area()), **mut))
    assert any(v.startswith(inv) for v, _ in r.violations), f"{inv} not detected"


def test_model_flags_a_stranding_order_in_the_capacity_band_and_the_real_loop_degrades_gracefully():
    p = Params(sync_mw=(60.0,), ren_mw=(), load_mw=(30.0, 22.0), gfm_pmax=40.0, base_sync_mw=0.0, handover_first=False)       # the v0.7 policy
    r = model_check(p)
    assert r.safe and r.complete_reachable and r.stuck and r.stalled                           # a path exists, but a wrong order strands the system
    assert not is_adequate(p)
    # the model over-approximates timing: the real loop happens to take the good order here ...
    assert BlackStartOrchestrator(mk([(30, Priority.CRITICAL), (22, Priority.NORMAL)]), max_time_s=900, handover_first=False).run().completed
    # ... and with more load than the synchronous capacity can carry (76 MW vs 60 MW) it stops gracefully at 68 %, after a completed hand-over
    big = BlackStartOrchestrator(mk([(30, Priority.CRITICAL), (22, Priority.NORMAL), (24, Priority.DEFERRABLE)]), max_time_s=900, handover_first=False).run()
    assert not big.completed and big.restored_fraction == pytest.approx(52 / 76) and any("grid-following" in e[2] for e in big.events)


@given(sync=st.lists(st.sampled_from([30.0, 60.0, 100.0, 150.0]), min_size=1, max_size=3), ren=st.lists(st.sampled_from([20.0, 50.0, 130.0]), max_size=2),
       loads=st.lists(st.sampled_from([5.0, 8.0, 12.0, 20.0, 30.0]), min_size=1, max_size=8), gfm=st.sampled_from([0.0, 20.0, 40.0]), base=st.sampled_from([0.0, 60.0]))
@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_property_guards_are_always_safe_and_live_when_capacity_is_adequate(sync, ren, loads, gfm, base):
    if gfm == 0.0 and base == 0.0:
        return                                                                                 # nothing energises the island: the orchestrator reports FAIL
    p = Params(tuple(sync), tuple(ren), tuple(loads), gfm, base)
    r = model_check(p)
    assert r.safe, r.violations[:1]                                                            # safety: for every system, adequate or not
    if is_adequate(p):                                                                         # liveness: with enough capacity nothing can strand the restart
        assert r.complete_reachable and not r.stuck and not r.stalled


@given(loads=st.lists(st.tuples(st.sampled_from([5, 8, 10, 12, 20, 30]), st.sampled_from(list(Priority))), min_size=3, max_size=8),
       extra=st.lists(st.tuples(st.sampled_from([40, 80, 120]), st.sampled_from([100, 240])), max_size=2))
@settings(max_examples=14, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_property_real_runs_conform_to_the_event_grammar_priority_order_and_frequency_bounds(loads, extra):
    a = mk(loads, extra)
    rep = BlackStartOrchestrator(a, max_time_s=1200).run()
    assert check_trace(rep.events, [(l.name, int(l.priority), l.p_mw) for l in a.loads]) == []
    assert rep.f_min > 48.4 and rep.f_max < 52.0                                               # with the v0.7 pickup freeze
    assert 0.0 <= rep.restored_fraction <= 1.0 + 1e-9
    if rep.completed:
        assert rep.events[-1][1] == "COMPLETE" and rep.restored_fraction == pytest.approx(1.0)


def test_check_trace_rejects_illegal_orders():
    ok = [(0.0, "ASSESS", "x"), (0.0, "ENERGIZE", "x"), (1.0, "PICKUP", "a 10 MW")]
    assert check_trace(ok) == []
    assert check_trace([(0.0, "ENERGIZE", "x")])                                              # no ASSESS first
    assert check_trace(ok + [(2.0, "COMPLETE", "x"), (3.0, "PICKUP", "b 5 MW")])              # nothing after COMPLETE
    assert check_trace(ok + [(0.5, "PICKUP", "b 5 MW")])                                      # time backwards
    assert check_trace(ok, [("zzz", 0, 5.0), ("a", 1, 10.0)])                                 # pickup 'a' before the more important 'zzz'


def test_handover_first_removes_the_capacity_band_stranding():
    p0 = Params(sync_mw=(60.0,), ren_mw=(), load_mw=(30.0, 22.0), gfm_pmax=40.0, base_sync_mw=0.0, handover_first=False)
    p1 = replace(p0, handover_first=True)
    r0, r1 = model_check(p0), model_check(p1)
    assert r0.stuck and r0.stalled                                                            # v0.7: 52 MW picked up while the battery forms the grid > 0.85 x 60 -> no hand-over, ever
    assert r1.safe and r1.complete_reachable and not r1.stuck and not r1.stalled              # v0.8: hand over first, pick up the last block at the 0.92 cover
    assert not is_adequate(p1) and is_adequate_handover_first(p1)                              # the adequacy condition itself is weaker with the new policy
    ev = BlackStartOrchestrator(mk([(30, Priority.CRITICAL), (22, Priority.NORMAL)]), max_time_s=900).run()
    assert ev.completed and check_trace(ev.events) == []


def test_handover_first_orchestrator_restores_what_the_old_policy_left_dark():
    loads = [(30, Priority.CRITICAL), (22, Priority.NORMAL)]
    new = BlackStartOrchestrator(mk(loads), max_time_s=900).run()
    assert new.completed and new.restored_fraction == pytest.approx(1.0) and new.f_min > 48.4
    pick = [e for e in new.events if e[1] == "PICKUP"]
    ho = [e for e in new.events if e[1] == "HANDOVER" and "grid-following" in e[2]]
    assert ho and pick[-1][0] > ho[0][0]                                                      # the block that does not fit before the hand-over goes in after it


@given(sync=st.lists(st.sampled_from([30.0, 60.0, 100.0, 150.0]), min_size=1, max_size=3), ren=st.lists(st.sampled_from([20.0, 50.0, 130.0]), max_size=2),
       loads=st.lists(st.sampled_from([5.0, 8.0, 12.0, 20.0, 30.0]), min_size=1, max_size=8), gfm=st.sampled_from([20.0, 40.0]), base=st.sampled_from([0.0, 60.0]))
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_property_handover_first_is_safe_and_live_under_the_weaker_adequacy_condition(sync, ren, loads, gfm, base):
    p = Params(tuple(sync), tuple(ren), tuple(loads), gfm, base)
    r = model_check(p)
    assert r.safe, r.violations[:1]
    if is_adequate_handover_first(p):
        assert r.complete_reachable and not r.stuck and not r.stalled
