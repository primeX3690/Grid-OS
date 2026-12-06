import numpy as np
import pytest

from gridos.l1_twin import ne39
from gridos.l1_twin.dlr import Conductor
from gridos.l5_intel.failure_prediction import CoolingFaultDetector, LineThermal, Transformer, rank_risks
from gridos.l5_intel.lookahead import screen
from gridos.l5_intel.loss_detection import Network, evaluate, synth
from gridos.l5_intel.monitor import AlarmManager, AlarmState, Point, Registry


def test_transformer_steady_state_matches_rated_values_and_aging_is_one_at_110c():
    t = Transformer("t")
    to, hs = t.steady(1.0, 30.0)
    assert to == pytest.approx(30 + 55) and hs == pytest.approx(30 + 55 + 25)
    assert Transformer.aging_factor([110.0])[0] == pytest.approx(1.0, rel=1e-6)
    assert Transformer.aging_factor([120.0])[0] > 1.9 * Transformer.aging_factor([110.0])[0] * 0.99


def test_transformer_simulation_converges_to_steady_and_lags_load():
    t = Transformer("t")
    r = t.simulate([100.0] * 3000, 30.0, dt_s=60.0, t_to0=40.0)
    assert r["top_oil"][-1] == pytest.approx(t.steady(1.0, 30.0)[0], abs=0.2)
    assert r["top_oil"][10] < r["top_oil"][-1] - 20                      # oil responds over hours, not minutes


def test_time_to_hotspot_overload_prediction():
    t = Transformer("t")
    to, hs = t.steady(0.7, 30.0)
    hit = t.time_to_hotspot(to, hs - to, [160.0] * 600, 30.0)
    safe = t.time_to_hotspot(to, hs - to, [90.0] * 600, 30.0)
    assert hit is not None and hit < 600 * 60 and safe is None


def test_cooling_fault_detector_detects_bias_but_not_noise():
    rng = np.random.default_rng(0); det = CoolingFaultDetector(1.0, 12.0)
    assert not any(det.update(60 + rng.normal(0, 0.5), 60.0) for _ in range(5000))
    det = CoolingFaultDetector(1.0, 12.0)
    n = next(i for i in range(5000) if det.update(60 + 8 + rng.normal(0, 0.5), 60.0))
    assert n < 20


def test_line_time_to_limit_and_ranking():
    L = LineThermal("l", Conductor())
    hit, tc = L.time_to_limit(70.0, np.full(200, 1200.0), 38.0, 0.6, 900.0)
    safe, _ = L.time_to_limit(70.0, np.full(200, 700.0), 38.0, 0.6, 900.0)
    assert hit is not None and safe is None and tc > 100
    r = rank_risks([{"name": "a", "time_to_limit_s": None, "margin_c": 5}, {"name": "b", "time_to_limit_s": 600, "margin_c": 1}, {"name": "c", "time_to_limit_s": 60, "margin_c": 2}])
    assert [x["name"] for x in r] == ["c", "b", "a"]


def test_registry_staleness_and_rollup():
    reg = Registry()
    for i in range(6):
        reg.add(Point(f"s{i // 3}/p{i % 3}", f"s{i // 3}", "r1", low=49, high=51, stale_s=10))
        reg.update(f"s{i // 3}/p{i % 3}", 50.0, 100.0)
    assert reg.update("s0/p0", 52.0, 101.0) == "high" and reg.update("s0/p1", 50.0, 101.0, quality="bad") is None
    roll = reg.rollup(105.0)
    assert roll["national"]["points"] == 6 and roll["national"]["stale"] == 0 and roll["national"]["bad_quality"] == 1
    assert len(reg.stale(110.5)) == 4                                    # 10.5 s old: stale; the two refreshed at t=101 are 9.5 s old


def test_alarm_state_machine_and_flood_collapse():
    am = AlarmManager(flood_n=3, flood_s=10.0)
    assert am.raise_("a", 0) == "raised" and am.raise_("a", 1) == "duplicate"
    am.ack("a", 2); assert am.alarms["a"].state == AlarmState.ACTIVE_ACK
    am.clear("a", 3); assert am.alarms["a"].state == AlarmState.NORMAL
    am.raise_("b", 4); am.clear("b", 5); assert am.alarms["b"].state == AlarmState.RTN_UNACK
    am.ack("b", 6); assert am.alarms["b"].state == AlarmState.NORMAL
    am.shelve("c", 100); assert am.raise_("c", 50) == "shelved"
    for i in range(8):
        am.raise_(f"x{i}", 20 + i * 0.1, group="sub")
    shown = am.presented()
    assert "FLOOD:sub" in shown and len(shown) < 8


def test_lookahead_flags_the_load_level_where_ne39_degrades():
    r = screen(ne39.load(), [1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    assert r["first_voltage_violation_min"] is not None and r["first_overload_min"] is not None
    assert r["first_voltage_violation_min"] > 10                         # base case itself is healthy
    assert r["solves_per_s"] > 5


def test_loss_detection_flags_theft_transformers_without_false_alarms():
    net = Network(tech_loss_frac=0.07)
    r = evaluate(net, mode="bypass", theft_frac=0.35, assumed_loss_frac=0.04)
    assert r["tp"] == r["theft_transformers"] and r["fp"] == 0
    assert evaluate(net, theft_tx=set(), assumed_loss_frac=0.04)["fp"] == 0


def test_loss_detection_misses_very_small_theft_and_ranking_beats_chance():
    net = Network(tech_loss_frac=0.07)
    small = evaluate(net, mode="bypass", theft_frac=0.05, assumed_loss_frac=0.04)
    assert small["fn"] > 0                                               # a limit of the method, kept visible
    night = evaluate(net, mode="night", theft_frac=0.2, assumed_loss_frac=0.04)
    assert night["thieves_in_top5"] >= 0.8 * night["thieves_total_in_found_tx"]
