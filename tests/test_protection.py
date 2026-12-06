import numpy as np
from gridos.l4_ai.gen_protection import GeneratorProtection
from gridos.sim.scenarios import generator_protection_demo, voltage_demo
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Generator
from gridos.common.types import GenKind


def test_ufls_coordinates_with_generator_protection_without_it_the_island_collapses():
    with_u, without = generator_protection_demo(True), generator_protection_demo(False)
    assert not with_u["blackout"] and not with_u["gen_trips"] and with_u["shed_mw"] > 0 and abs(with_u["f"][-1] - 50) < 0.5
    assert without["blackout"] and len(without["gen_trips"]) >= 2
    assert all("under-frequency" in t[3] for t in without["gen_trips"])


def test_definite_time_stages_respect_their_delays_and_reset():
    a = Area("x", generators=[Generator("g", GenKind.GAS, 100, inertia_h=4)])
    a.f = 47.9
    prot = GeneratorProtection()
    t = 0.0
    for _ in range(100):                     # 10 s at 47.9 Hz: the 48.0 Hz stage needs 20 s -> must NOT trip yet
        t += 0.1; assert not prot.step(t, 0.1, {"x": a})
    a.f = 49.0
    for _ in range(10):
        prot.step(t, 0.1, {"x": a})          # recovery resets the timer
    a.f = 47.9
    for _ in range(150):                     # another 15 s: still below the 20 s delay
        t += 0.1; assert not prot.step(t, 0.1, {"x": a})
    for _ in range(60):
        t += 0.1
        if prot.step(t, 0.1, {"x": a}):
            break
    assert prot.trips and "48.0" in prot.trips[0][3]


def test_voltage_stages_use_terminal_voltage():
    a = Area("x", generators=[Generator("g", GenKind.GAS, 100, inertia_h=4)])
    prot = GeneratorProtection()
    out = []
    for i in range(10):
        out += prot.step(i * 0.1, 0.1, {"x": a}, {("x", "g"): 0.7})
    assert out and "under-voltage" in out[0][3]


def test_oel_inverse_time_holds_voltage_then_runs_back():
    base = voltage_demo(True)
    oel = voltage_demo(True, oel={"ceiling": 1.5, "k": 12.5})
    assert oel["min_vm"][5] > base["min_vm"][5] + 0.02                    # extra reactive capability while the limiter times out
    t_oel = [e[0] for e in oel["events"] if e[1] == "OEL_ACTIVE"]
    assert t_oel and min(t_oel) >= 8.0                                    # not before the inverse-time delay
    assert oel["min_vm"][15] < oel["min_vm"][5] - 0.05                    # runback => voltage dip after the limiter acts
    assert not [e for e in base["events"] if e[1] == "OEL_ACTIVE"]
