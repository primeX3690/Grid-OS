import pytest
from gridos.l1_twin.machine import SMIB, PSSParams
from gridos.l4_ai.gen_protection import (GeneratorProtection, LossOfSyncConfig, LossOfSyncRelay, VoltsPerHzRelay)
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Generator, LoadBlock
from gridos.common.types import GenKind
from gridos.sim import machine_demo as D


def test_pss_turns_a_negatively_damped_mode_into_a_damped_one_small_signal_and_in_time():
    r = D.pss_damping()
    assert r["no_pss"]["damping_ratio"] < 0 < r["pss"]["damping_ratio"] and r["pss"]["damping_ratio"] > 0.1
    assert r["no_pss"]["peak_dw_last_3s"] > 10 * r["no_pss"]["peak_dw_1_3s"]      # growing oscillation
    assert r["pss"]["peak_dw_last_3s"] < 1e-3 * r["pss"]["peak_dw_1_3s"]          # decaying


def test_initialisation_is_an_equilibrium():
    m = SMIB()
    d = m.deriv(m.x)
    assert abs(d).max() < 1e-9 and abs(m.outputs()["p_t"] - 0.9) < 1e-9 and abs(m.outputs()["q_t"] - 0.3) < 1e-9


def test_uel_keeps_the_machine_in_synchronism_when_the_avr_would_under_excite_it():
    no, yes = D.uel_case(False), D.uel_case(True)
    assert no["slipped"] and not yes["slipped"]
    assert yes["final_q_pu"] >= -0.12                                               # held at the limit line (-0.10)
    assert yes["final_vt_pu"] > 1.10                                                 # the price: terminal voltage is no longer regulated
    assert yes["vhz_trip_s"] is not None                                             # ... and that voltage then trips V/Hz: limiters must be coordinated
    assert not D.uel_case(False, vstep=1.0)["slipped"]                               # control: without the voltage rise nothing happens


def test_loss_of_sync_relay_trips_at_the_pole_slip_and_not_on_stable_swings_or_faults():
    rows = D.los_scan((0.05, 0.1, 0.15, 0.2))
    stable, unstable = [r for r in rows if r["stable"]], [r for r in rows if not r["stable"]]
    assert stable and unstable
    assert all(r["relay_trip_s"] is None and r["fault_blocked"] >= 1 for r in stable)      # fault seen, swing survived: no trip
    for r in unstable:
        assert r["relay_trip_s"] == pytest.approx(r["t_delta_180_s"], abs=0.05)             # trips when delta passes 180 deg


def test_los_known_limit_very_fast_slips_are_missed():
    r = D.fault_case(0.4)
    assert not r["stable"] and r["relay_trip_s"] is None


def test_los_relay_fault_jump_is_blocked():
    rel = LossOfSyncRelay(LossOfSyncConfig())
    for t, z in ((0.0, 5 + 0.1j), (0.01, 0.02 + 0.1j), (0.02, 0.02 + 0.1j), (0.03, 5 + 0.1j)):
        rel.step(t, z)
    assert rel.tripped_at is None and rel.blocked_faults == 1


def test_vhz_inverse_time_matches_its_curve():
    for m, expect in ((1.2, 1.4 / (1.44 - 1.21)), (1.4, 1.4 / (1.96 - 1.21))):
        r, t = VoltsPerHzRelay(), 0.0
        while not r.step(t, 0.01, m) and t < 30:
            t += 0.01
        assert r.tripped_at == pytest.approx(expect, abs=0.05)
    r = VoltsPerHzRelay()
    assert not any(r.step(i * 0.1, 0.1, 1.09) for i in range(1000))                 # below pickup never trips


def test_vhz_low_frequency_raises_the_ratio_in_the_area_protection():
    a = Area("x"); a.generators.append(Generator("g", GenKind.GAS, 100, inertia_h=4, p_set=50, p=50)); a.loads.append(LoadBlock("l", 50))
    prot = GeneratorProtection()
    a.f = 47.8                                                                       # 0.956 pu -> V/Hz = 1.05/0.956 = 1.10+; above pickup only with the frequency
    trips, t = [], 0.0
    for _ in range(4000):
        trips += prot.step(t, 0.01, {"x": a}, {("x", "g"): 1.12}); t += 0.01
    assert trips and "volts/Hz" in trips[0][3]
