import pytest
from gridos.common.types import GenKind
from gridos.l1_twin.area import Area
from gridos.l1_twin.grid import GridTwin, Tie
from gridos.l1_twin.hil import LoopbackHIL
from gridos.l1_twin.telemetry import SimulatedDriver, TelemetryHub
from gridos.sim.scenarios import build_demo_area, _settle


def test_steady_state_holds_frequency():
    a = build_demo_area(); _settle(a, None, 0.05, 30)
    assert abs(a.f - 50.0) < 0.02


def test_generation_loss_drops_frequency_then_governor_arrests():
    a = build_demo_area(); _settle(a, None, 0.05, 5)
    a.trip_generator("gas-1" if a.generators[1].p > 0 else "hydro-1")
    f0 = a.f
    for _ in range(int(20 / 0.05)):
        a.step(0.05)
    assert a.f < f0 and a.f > 47.0


def test_blackout_zeroes_everything():
    a = build_demo_area(); a.blackout()
    assert a.f == 0 and a.generation_mw == 0 and a.load_mw == 0 and not a.energized


def test_mixed_frequency_requires_hvdc():
    tw = GridTwin()
    tw.add_area(Area("A", 50.0)); tw.add_area(Area("B", 60.0))
    with pytest.raises(ValueError):
        tw.add_tie(Tie("A", "B", 100, "AC"))
    tw.add_tie(Tie("A", "B", 100, "HVDC", 300))
    assert 0.95 < tw.ties[0].efficiency() < 1.0


def test_telemetry_roundtrip_and_control():
    a = build_demo_area(); hub = TelemetryHub(); d = SimulatedDriver(a); hub.add(d)
    assert hub.poll() > 5 and "demo/f_hz" in hub.latest
    d.write("demo/bat:bess-1", 10.0)
    assert a.batteries[0].p == 10.0


def test_hil_loopback_contract():
    a = build_demo_area(); h = LoopbackHIL(a)
    frame = h.exchange({"bat:bess-1": 5.0})
    assert "f_hz" in frame.measurements and frame.measurements["soc:bess-1"] <= 0.7
