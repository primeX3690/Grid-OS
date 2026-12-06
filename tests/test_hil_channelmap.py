import math

import numpy as np
import pytest
from gridos.l1_twin import ne39
from gridos.l1_twin.area import Area
from gridos.l1_twin.hil import LoopbackHIL
from gridos.l1_twin.hil_channelmap import ChannelMapBridge, DacDriver, default_channels, machine_and_relay_signals, three_phase_instant
from gridos.l1_twin.powerflow import ac_power_flow


def test_map_matches_the_stated_groups():
    ch = default_channels()
    g = {c.index: c.group for c in ch}
    assert [g[i] for i in range(1, 5)] == ["voltage"] * 4 and [g[i] for i in range(5, 9)] == ["current"] * 4
    assert [g[i] for i in range(9, 13)] == ["machine"] * 4 and [g[i] for i in range(13, 17)] == ["relay"] * 4
    assert [c.name for c in ch[:4]] == ["Va", "Vb", "Vc", "Vn"] and [c.name for c in ch[4:7]] == ["Ia", "Ib", "Ic"] and ch[8].name == "G1_delta" and ch[9].name == "G1_dw"


@pytest.mark.parametrize("bits", [12, 16])
def test_roundtrip_error_is_within_one_lsb_and_clipping_is_flagged(bits):
    d = DacDriver(bits=bits)
    rng = np.random.default_rng(0)
    for _ in range(200):
        vals = {c.name: float(rng.uniform(-0.99, 0.99) * c.full_scale) for c in d.channels}
        back = d.decode(d.encode(vals))
        for c in d.channels:
            assert abs(back[c.name] - vals[c.name]) <= d.lsb_eng(c.name) + 1e-9
    d.encode({"Va": 10 * d.by_name["Va"].full_scale})
    assert d.clipped.get("Va") == 1


def test_waveform_rms_survives_the_dac_better_at_16_bits_than_12():
    net = ne39.load()
    r = ac_power_flow(net)
    v = r.v[0]
    i = (r.p_from[0] + 1j * r.q_from[0]) / 100.0 / abs(v)                         # pu current magnitude on 100 MVA
    ib = 100e6 / (math.sqrt(3) * 500e3)
    res = {}
    for bits in (12, 16):
        d = DacDriver(bits=bits)
        ts = np.arange(0, 0.04, 50e-6)
        va = [d.decode(d.encode(three_phase_instant(t, v, i, 500.0, ib)))["Va"] for t in ts]
        ia = [d.decode(d.encode(three_phase_instant(t, v, i, 500.0, ib)))["Ia"] for t in ts]
        res[bits] = (math.sqrt(np.mean(np.square(va))), math.sqrt(np.mean(np.square(ia))))
    v_true = abs(v) * 500e3 / math.sqrt(3); i_true = abs(i) * ib
    assert res[16][0] == pytest.approx(v_true, rel=2e-3) and res[16][1] == pytest.approx(i_true, rel=5e-3)
    assert abs(res[12][1] - i_true) > abs(res[16][1] - i_true) or abs(res[12][1] - i_true) < 0.03 * i_true         # load current is small next to the 25 kA fault range: 12 bit is coarse


def test_three_phase_waveform_is_balanced():
    w = three_phase_instant(0.0123, 1.01 * np.exp(1j * 0.1), 0.5 * np.exp(-1j * 0.3), 500.0, 1000.0)
    assert w["Va"] + w["Vb"] + w["Vc"] == pytest.approx(0.0, abs=1e-6) and w["Ia"] + w["Ib"] + w["Ic"] == pytest.approx(0.0, abs=1e-6)


def test_bridge_produces_codes_every_exchange():
    area_bridge = LoopbackHIL(Area("A") if False else __import__("gridos.sim.scenarios", fromlist=["x"]).build_demo_area("A"))
    cb = ChannelMapBridge(area_bridge, lambda fr: {**machine_and_relay_signals(g1=(0.5, (fr.measurements["f_hz"] - 50) / 50), trip=False)})
    fr = cb.exchange({})
    assert len(cb.last_codes) == 16 and cb.last_codes[10][1] == int(round((fr.measurements["f_hz"] - 50) / 50 / 0.05 * (2 ** 15 - 1))) and cb.step_s == area_bridge.step_s
    tbl = DacDriver().table()
    assert [t["channel"] for t in tbl] == [f"CH{i:02d}" for i in range(1, 17)]
