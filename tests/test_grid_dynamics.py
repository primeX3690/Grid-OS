import struct

import numpy as np
import pytest

from gridos.common.types import GenKind
from gridos.l1_twin.area import Area
from gridos.l1_twin.comtrade import load_comtrade
from gridos.l1_twin.components import Generator, LoadBlock
from gridos.l1_twin.hil_driver import replay_comtrade
from gridos.l1_twin.inverter_gfm import GridFormingInverter, thd_percent
from gridos.l1_twin.protection_coord import (
    BreakerFailureRelay,
    DistanceZoneSettings,
    IDMTOvercurrentRelay,
    distance_zone_trip_time,
    idmt_trip_time,
)
from gridos.l1_twin.multiarea import MultiAreaSystem
from gridos.l4_ai.agc import AGC


def test_secondary_agc_restores_frequency_after_load_step():
    generator = Generator("G1", GenKind.THERMAL, 100, p_set=50, p=50, tg=2, ramp_mw_s=20)
    area = Area("A", generators=[generator], loads=[LoadBlock("load", 50)], f=50)
    system = MultiAreaSystem({"A": area})
    system.agc = AGC(ki=0.15).bind(system)
    area.loads[0].p_mw += 5

    for _ in range(3000):
        system.step(0.02)

    assert area.f == pytest.approx(50.0, abs=0.03)
    assert system.agc.ace["A"] == pytest.approx(0.0, abs=1.0)
    assert system.agc.frequency_status(system)["A"]


def test_inverter_gfm_droop_and_thd():
    gfm = GridFormingInverter(100, mode="GFM", p_set_mw=50, response_tau_s=0.0)
    gfl = GridFormingInverter(100, mode="GFL", p_set_mw=50, response_tau_s=0.0)
    assert gfm.step(0.1, 49.8) == pytest.approx(58.0)
    assert gfl.step(0.1, 49.8) == pytest.approx(50.0)

    fs = 10_000
    t = np.arange(fs) / fs
    clean = np.sin(2 * np.pi * 50 * t)
    distorted = clean + 0.05 * np.sin(2 * np.pi * 150 * t)
    assert thd_percent(clean, fs) < 1e-8
    assert thd_percent(distorted, fs) == pytest.approx(5.0, rel=1e-5)
    partial_t = np.arange(2100) / fs
    partial_cycles = np.sin(2 * np.pi * 50 * partial_t) + 0.05 * np.sin(2 * np.pi * 150 * partial_t)
    assert thd_percent(partial_cycles, fs) == pytest.approx(5.0, rel=1e-5)
    assert gfm.rides_through(0.2, 0.1)
    assert not gfm.rides_through(0.1, 0.1)


def test_iec_idmt_and_distance_zone_grading():
    expected = idmt_trip_time(10, 1, 1, "standard_inverse")
    assert expected == pytest.approx(0.14 / (10**0.02 - 1))
    assert idmt_trip_time(1, 1) == float("inf")
    relay = IDMTOvercurrentRelay(1)
    for _ in range(1000):
        tripped = relay.step(10, expected / 1000)
    assert tripped and relay.elapsed_s == pytest.approx(expected)
    relay = BreakerFailureRelay(0.1, ("bus-tie", "adjacent-line"))
    assert not relay.step(True, False, 0.05)
    assert relay.step(True, False, 0.05)
    assert relay.backup_targets == ("bus-tie", "adjacent-line")
    settings = DistanceZoneSettings()
    assert distance_zone_trip_time(0.5 + 0j, 1 + 0j, settings) == (1, settings.t1_s)
    assert distance_zone_trip_time(1.0 + 0j, 1 + 0j, settings) == (2, settings.t2_s)
    assert distance_zone_trip_time(1.5 + 0j, 1 + 0j, settings) == (3, settings.t3_s)


def test_governor_deadband_and_ramp_limit():
    generator = Generator("G", GenKind.THERMAL, 100, p_set=50, p=50, ramp_mw_s=1, governor_deadband_hz=0.05)
    assert generator.step(1, 0.04 / 50) == pytest.approx(50.0)
    assert generator.step(1, -0.2 / 50) == pytest.approx(51.0)


def _cfg(file_type):
    return "\n".join([
        "TEST,REC,1999",
        "3,2A,1D",
        "1,VA,A,,kV,0.1,0,0,-32768,32767,1,1,P",
        "2,IA,A,,A,2,1,0,-32768,32767,1000,5,S",
        "1,TRIP,,,0",
        "50",
        "1",
        "1000,2",
        "01/01/2020,00:00:00.000000",
        "01/01/2020,00:00:00.001000",
        file_type,
        "1",
    ])


@pytest.mark.parametrize("file_type", ["ASCII", "BINARY"])
def test_comtrade_playback_converts_and_injects_samples(tmp_path, file_type):
    cfg = tmp_path / "fault.cfg"
    dat = tmp_path / "fault.dat"
    cfg.write_text(_cfg(file_type))
    if file_type == "ASCII":
        dat.write_text("1,1000,10,20,1\n2,2000,11,21,0\n")
    else:
        dat.write_bytes(struct.pack("<IIhhH", 1, 1000, 10, 20, 1) + struct.pack("<IIhhH", 2, 2000, 11, 21, 0))

    record = load_comtrade(cfg)
    seen = []
    assert replay_comtrade(record, seen.append) == 2
    assert seen[0].analog == {"VA": 1.0, "IA": 8200.0}
    assert seen[0].digital == {"TRIP": True}
    assert seen[1].time_s == pytest.approx(0.002)

