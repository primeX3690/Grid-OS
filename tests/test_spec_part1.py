"""Design-note part 1: grid state vector S_t, anomaly trigger A_x, dynamic rerouting execution (plain asserts)."""
import numpy as np

from gridos.common.types import EnergyPacket, GenKind, Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Generator
from gridos.l1_twin.grid import GridTwin, Tie
from gridos.l1_twin.powerflow import Network, PowerFlowError, ac_power_flow
from gridos.l1_twin.state_vector import (HarmonicFilter, PhaseTracker, ZeroCrossing, hold_prediction_error, synth_waveform)
from gridos.l3_packets.router import EnergyRouter
from gridos.l4_ai.anomaly_trigger import AnomalyTrigger, line_lmn, line_vcpi
from gridos.l4_ai.cascade_protection import CascadeProtectionEngine, ProtectionContext, StateVector
from gridos.l4_ai.islanding import IslandingPlanner, ZoneNet, ZoneNode, cascade_exposure
from gridos.l4_ai.kinetic import Feeder, KineticLoop, RecordingSink
from gridos.l4_ai.priority_sched import DEFAULT_CLASSES, PriorityScheduler, plan_shed
from gridos.l4_ai.rerouting import DynamicRerouter

FS = 20000


# ----------------------------------------------------------------------------- S_t: harmonic filter
def test_harmonic_filter_recovers_fundamental_and_thd():
    t = np.arange(0, 1.0, 1 / FS)
    x = synth_waveform(t, 50.0, 1.0, 0.3, {5: 0.08, 7: 0.05, 3: 0.03}, noise=0.002, seed=2)
    ph = HarmonicFilter(FS, 50.0).run(x)[40:]
    assert abs(np.mean([p.mag for p in ph]) - 1.0) < 0.01
    assert abs(np.mean([p.thd for p in ph]) - np.hypot(np.hypot(0.08, 0.05), 0.03)) < 0.01
    assert max(abs(p.f - 50.0) for p in ph) < 0.02


def test_harmonic_filter_tracks_off_nominal_frequency():
    t = np.arange(0, 1.0, 1 / FS)
    ph = HarmonicFilter(FS, 50.0).run(synth_waveform(t, 49.8, 1.0, 0.0, {5: 0.08}))[40:]
    assert abs(np.mean([p.f for p in ph]) - 49.8) < 0.005
    assert abs(np.mean([p.mag for p in ph]) - 1.0) < 0.01


def test_harmonics_do_not_cause_false_rocof_alarms():
    """Inverter-style distortion: the naive zero-crossing estimate raises RoCoF alarms, the filtered state vector does not."""
    t = np.arange(0, 2.0, 1 / FS)
    x = synth_waveform(t, 50.0, 1.0, 0.3, {5: 0.12, 7: 0.08, 11: 0.05, 13: 0.04}, noise=0.01, seed=2)
    zc = ZeroCrossing.frequency(x, FS)
    ph = HarmonicFilter(FS, 50.0).run(x)[40:]

    def alarms(freqs, times):
        at = AnomalyTrigger()
        return sum(1 for tt, f in zip(times, freqs) for e in at.update_frequency(tt, f) if e.kind == "ROCOF")

    assert alarms(zc, np.arange(len(zc)) * 0.02) >= 1
    assert alarms([p.f for p in ph], np.arange(len(ph)) * 0.001 + 0.04) == 0


# ----------------------------------------------------------------------------- S_t: 30 s prediction
def _predict_err(sig, dt=0.1, horizon=30.0, r=0.09):
    pt = PhaseTracker(["a"], r={"a": r})
    n, h = len(sig), int(horizon / dt)
    P, O = [], []
    for i in range(n):
        pt.update(i * dt, {"a": sig[i]})
        if i >= 600 and i + h < n:
            P.append(pt.predict(horizon)["a"]); O.append(sig[i + h])
    return float(np.sqrt(np.mean((np.array(P) - np.array(O)) ** 2))), pt


def test_predictor_beats_hold_on_a_trend_by_a_wide_margin():
    rng = np.random.default_rng(0)
    tt = np.arange(3000) * 0.1
    ang = 10 + 0.15 * tt + rng.normal(0, 0.3, 3000)
    err, pt = _predict_err(ang)
    assert pt.mode("a") == "trend"
    assert err < 0.2 * hold_prediction_error(ang, 300)


def test_predictor_is_bounded_on_oscillation_and_says_so():
    rng = np.random.default_rng(0)
    tt = np.arange(3000) * 0.1
    osc = 10 + 3 * np.sin(2 * np.pi * 0.13 * tt) + rng.normal(0, 0.3, 3000)
    err, pt = _predict_err(osc)
    assert pt.mode("a") == "oscillatory"
    assert err < 3.0                              # = amplitude/sqrt(2): the fallback is the window mean, no blow-up
    assert 6.0 < pt.predict(30.0)["a"] < 14.0


def test_predicted_phase_deviation_flags_a_drifting_line():
    tr = PhaseTracker(["a", "b"], r={"a": 0.01, "b": 0.01})
    for i in range(600):
        t = i * 0.1
        tr.update(t, {"a": 0.4 * t, "b": 0.0})
    assert abs(tr.deviation("a", "b", 30.0) - (0.4 * 90.0)) < 1.0
    ev = AnomalyTrigger().update_phase(60.0, {"a-b": tr.deviation("a", "b", 30.0)})
    assert ev and ev[0].kind == "PHASE"


# ----------------------------------------------------------------------------- A_x: RoCoF / band / VCPI
def test_rocof_acts_on_rate_not_level():
    slow = AnomalyTrigger()                                     # 50 -> 49.5 Hz over 50 s: no trigger
    ev = [e for i in range(500) for e in slow.update_frequency(i * 0.1, 50.0 - 0.001 * i)]
    assert not [e for e in ev if e.kind == "ROCOF"]
    fast = AnomalyTrigger()                                     # 0.2 Hz in 0.1 s: instant
    out = []
    for i in range(30):
        f = 50.0 if i < 20 else 50.0 - 0.2 * (i - 19) / 1.0
        out += fast.update_frequency(i * 0.01, f)
    assert any(e.kind == "ROCOF" and e.action == "INSTANT" for e in out)


def test_band_violation_needs_persistence():
    at = AnomalyTrigger()
    assert not at.update_frequency(0.0, 49.4)
    assert not at.update_frequency(0.1, 49.4)
    ev = at.update_frequency(0.25, 49.4)
    assert ev and ev[0].kind == "BAND" and ev[0].action == "REROUTE"
    at2 = AnomalyTrigger()
    at2.update_frequency(0.0, 49.4)
    assert not at2.update_frequency(0.1, 49.52)                # back inside the band before the delay: no BAND trigger
    assert not at2.update_frequency(0.35, 49.4)               # the timer restarted


def _two_bus(p, pf=0.95, r=0.02, x=0.1):
    q = p * np.tan(np.arccos(pf))
    bus = np.array([[0, 3, 0, 0, 0, 0, 1, 1.0, 0, 110, 1, 1.1, 0.9], [1, 1, p, q, 0, 0, 1, 1.0, 0, 110, 1, 1.1, 0.0]], float)
    gen = np.array([[0, 0, 0, 1e3, -1e3, 1.0, 1, 1, 1e3, -1e3]], float)
    br = np.array([[0, 1, r, x, 0, 0, 0, 0, 1.0, 0, 1, -360, 360]], float)
    return Network("2bus", 100.0, bus, gen, br)


def test_vcpi_is_monotone_and_reaches_one_at_the_nose():
    for pf in (0.95, 0.8, 1.0):
        last, vals = None, []
        for p in np.arange(10, 700, 0.5):
            net = _two_bus(p, pf)
            try:
                r = ac_power_flow(net)
            except PowerFlowError:
                break
            vals.append(float(line_vcpi(net, r)[0])); last = r
        assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))
        assert vals[0] < 0.05
        assert vals[-1] > 0.99                                  # the last converged point sits on the nose
        assert vals[-1] <= 1.0 + 1e-3


def test_older_lmn_index_does_not_reach_one_which_is_why_it_is_not_the_trigger():
    last = None
    for p in np.arange(10, 700, 0.5):
        net = _two_bus(p, 0.95)
        try:
            r = ac_power_flow(net)
        except PowerFlowError:
            break
        last = line_lmn(net, r)[0]
    assert last < 0.9


def test_vcpi_trigger_levels():
    at = AnomalyTrigger()
    ev = at.update_vcpi_values(0.0, {"l1": 0.5, "l2": 0.75, "l3": 0.95})
    assert [(e.where, e.level) for e in ev] == [("l2", "WATCH"), ("l3", "ACT")]


# ----------------------------------------------------------------------------- priority-based shedding
LOADS = {"hospital": 30, "data_center": 50, "heavy_industry": 250, "residential": 350, "commercial": 200,
         "transport": 70, "ev_flexible": 30, "defence": 20}


def test_shedding_takes_residential_before_anything_protected_and_never_protected():
    p = plan_shed(LOADS, 120)
    assert p.feasible and abs(p.shed_mw - 120) < 1e-6
    for k in ("hospital", "data_center", "heavy_industry", "defence"):
        assert p.by_class[k] == 0.0
    assert p.by_class["residential"] > p.by_class["commercial"] > 0
    big = plan_shed(LOADS, 5000)
    assert not big.feasible and big.unmet_mw > 0               # reported, protected loads still untouched
    assert all(big.by_class[k] == 0.0 for k in ("hospital", "data_center", "heavy_industry", "defence"))


def test_low_power_tier_is_used_before_disconnection():
    s = PriorityScheduler().schedule({"residential": 400.0}, 40.0)
    assert s["low_power_mw"] == 40.0 and s["disconnected_mw"] == 0.0
    s2 = PriorityScheduler().schedule({"residential": 400.0}, 100.0)
    assert s2["disconnected_mw"] > 0 and abs(s2["plan"].shed_mw - 100.0) < 1e-6


def test_storage_headroom_reduces_shedding():
    assert plan_shed(LOADS, 120, headroom_mw=120).shed_mw == 0.0


# ----------------------------------------------------------------------------- islanding
def _zones():
    nodes = {"A": ZoneNode("A", 800, {"residential": 300, "hospital": 20, "heavy_industry": 200}, 50),
             "B": ZoneNode("B", 300, {"residential": 250, "hospital": 30, "heavy_industry": 100, "commercial": 100}, 10),
             "C": ZoneNode("C", 600, {"residential": 200, "commercial": 100, "heavy_industry": 100}, 60),
             "D": ZoneNode("D", 300, {"residential": 150, "commercial": 80, "heavy_industry": 50}, 40)}
    return ZoneNet(nodes, [("A", "B", 120, 100), ("C", "B", 30, 100), ("A", "C", 0, 300), ("C", "D", -20, 200)])


def test_islanding_isolates_the_stressed_sector_and_keeps_protected_loads():
    net = _zones()
    assert cascade_exposure(net)                                # the A-B tie is overloaded: a cascade path exists
    pl = IslandingPlanner(net).plan({"B"})
    assert pl.island == frozenset({"B"}) and pl.feasible
    assert pl.shed_by_class["hospital"] == 0 and pl.shed_by_class["heavy_industry"] == 0
    assert pl.shed_by_class["residential"] > 0
    assert pl.remainder_loss_mw <= pl.remainder_reserve_mw + 1e-9
    assert pl.remainder_load_frac >= 0.5


def test_islanding_never_isolates_the_main_grid():
    net = _zones()
    pl = IslandingPlanner(net, keep={"A"}).plan({"B"})
    assert "A" not in pl.island


# ----------------------------------------------------------------------------- rerouting + engine + kinetic loop
def _router():
    tw = GridTwin()
    for n in "ABCD":
        tw.add_area(Area(n))
    for a, b, c in (("A", "B", 200), ("A", "C", 200), ("C", "B", 200), ("B", "D", 300)):
        tw.add_tie(Tie(a, b, c, "HVDC", 100))
    return EnergyRouter(tw)


def test_reroute_bypasses_a_corridor_and_serves_everything_when_capacity_exists():
    rt = _router()
    pk = [EnergyPacket("A", "B", 100, 900, Priority.CRITICAL), EnergyPacket("A", "D", 80, 900, Priority.NORMAL)]
    rr = DynamicRerouter(rt).bypass(pk, {"A": 400}, [("A", "B")])
    assert rr.fully_served and rr.moved_packets
    for a in rr.after.allocations:
        assert ("A", "B") not in list(zip(a.path, a.path[1:]))
    assert rr.max_utilisation <= 1.0 + 1e-9 and rr.compute_ms < 50


def test_engine_rocof_sheds_by_priority_and_loop_never_opens_protected_feeders():
    eng = CascadeProtectionEngine()
    ctx = ProtectionContext(loads_mw=dict(LOADS), ek_mws=4000.0, storage_headroom_mw=0.0)
    acts = []
    for i in range(30):
        f = 50.0 if i < 20 else 50.0 - 0.25 * (i - 19)
        acts += eng.step(StateVector(i * 0.01, f), ctx)
    shed = [a for a in acts if a.kind == "SHED"]
    assert shed and shed[0].mw > 0 and shed[0].detail.by_class["hospital"] == 0
    feeders = [Feeder("hosp-1", "hospital", 30, True), Feeder("res-1", "residential", 100), Feeder("res-2", "residential", 100),
               Feeder("res-3", "residential", 150), Feeder("com-1", "commercial", 100), Feeder("com-2", "commercial", 100)]
    sink = RecordingSink()
    loop = KineticLoop(sink, feeders)
    cmds = loop.handle(shed[0])
    assert cmds and all(c.target != "hosp-1" for c in sink.sent)
    assert loop.loop_us < 50_000


def test_engine_band_trigger_reroutes_then_islands_when_reroute_cannot_serve():
    rt = _router()
    eng = CascadeProtectionEngine(rerouter=DynamicRerouter(rt))
    ctx = ProtectionContext(packets=[EnergyPacket("A", "B", 150, 900)], surplus={"A": 400}, edge_of={"area": ("A", "B")})
    acts = []
    for i in range(40):
        acts += eng.step(StateVector(i * 0.05, 49.3), ctx)
    assert acts and acts[0].kind == "REROUTE" and acts[0].ok
    # now make the packet impossible to serve without the corridor: only a single path A-B
    tw = GridTwin(); tw.add_area(Area("A")); tw.add_area(Area("B")); tw.add_tie(Tie("A", "B", 200, "HVDC", 100))
    eng2 = CascadeProtectionEngine(rerouter=DynamicRerouter(EnergyRouter(tw)))
    ctx2 = ProtectionContext(packets=[EnergyPacket("A", "B", 150, 900)], surplus={"A": 400}, edge_of={"area": ("A", "B")},
                             zone_net=_zones(), stressed_zones={"B"})
    acts2 = []
    for i in range(40):
        acts2 += eng2.step(StateVector(i * 0.05, 49.3), ctx2)
    assert acts2[0].kind == "ISLAND" and acts2[0].detail.feasible
