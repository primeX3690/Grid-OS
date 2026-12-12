import math
import socket
import threading

import pytest
from gridos.l1_twin.hil_channelmap import PROFILES
from gridos.l1_twin.hil_driver import (AnalogOutputDriver, BackendError, CallbackBackend, FileBackend, FixedStepLoop, IOMap, LoopbackBackend, MachineBlock, UdpBackend, pack_frame,
                                       unpack_frame, frame_format)


def test_frame_roundtrip_and_corruption_rejected():
    codes = list(range(-8, 8))
    f = pack_frame(7, 16, codes)
    assert unpack_frame(f) == (7, 16, codes) and "CRC32" in frame_format()
    for i in range(len(f)):
        bad = bytearray(f); bad[i] ^= 0x01
        with pytest.raises(ValueError):
            unpack_frame(bytes(bad))
    with pytest.raises(ValueError):
        unpack_frame(f[:-1])


def test_iomap_covers_ch01_to_ch16_in_order_and_produces_a_balanced_frame():
    m = IOMap()
    fr = m.frame(0.0123, 1.01 * complex(math.cos(0.1), math.sin(0.1)), 0.5 * complex(math.cos(-0.3), math.sin(-0.3)), g1=(0.5 + 2 * math.pi, 0.001), trip=True)
    assert len(fr) == 16 and fr["Va"] + fr["Vb"] + fr["Vc"] == pytest.approx(0, abs=1e-6) and fr["relay_trip"] == 1.0 and fr["G1_delta"] == pytest.approx(0.5)
    from gridos.l1_twin.hil_driver import RelayBlock
    class Bad(MachineBlock):
        channels = ("x", "G1_dw", "G2_delta", "G2_dw")
    with pytest.raises(ValueError):
        IOMap(machine=Bad())


def test_driver_encodes_at_plus_minus_10v_16bit_tracks_saturation_and_writes_frames():
    be = LoopbackBackend()
    d = AnalogOutputDriver(be, "OP5340")
    assert d.profile.v_range == 10.0 and d.profile.bits == 16 and d.dac.lsb_v == pytest.approx(20 / 65536)
    for i in range(6):
        assert d.update({"Ia": 40e3 if i in (2, 3) else 1e3})
    assert len(be.frames) == 6 and max(abs(v) for fr in be.frames for v in fr[2]) <= 10.0 + 1e-9
    rep = d.dac.saturation_report()["Ia"]
    assert rep["samples"] == 2 and rep["longest_run"] == 2 and rep["first_sample"] == 2 and rep["max_overshoot_x_rail"] == pytest.approx(1.6)


def test_backend_failures_go_to_the_safe_state_with_hold_or_zero():
    state = {"fail": False, "out": []}
    def w(volts):
        if state["fail"]:
            raise RuntimeError("sdk down")
        state["out"].append(volts)
    d = AnalogOutputDriver(CallbackBackend(w, operation_mode="CLOSED_LOOP"), fail_policy="zero", max_consecutive_errors=2)
    assert d.update({"Va": 1e5})
    state["fail"] = True
    assert not d.update({"Va": 1e5}) and not d.safe
    assert not d.update({"Va": 1e5}) and d.safe and d.stats.backend_errors == 2
    state["fail"] = False
    assert not d.update({"Va": 1e5})                                      # refuses to write until someone resets after a safe-state
    d.safe_state("operator")
    assert state["out"][-1] == [0.0] * 16
    d.reset(); assert d.update({"Va": 1e5})
    h = AnalogOutputDriver(LoopbackBackend(), fail_policy="hold")
    h.update({"Va": 2e5}); h.safe_state("x")
    assert h.backend.frames[-1][2] == h.backend.frames[-2][2]


def test_watchdog_forces_safe_state_when_frames_stop():
    now = {"t": 0.0}
    d = AnalogOutputDriver(LoopbackBackend(), watchdog_s=0.5, clock=lambda: now["t"])
    d.update({"Va": 1.0})
    now["t"] = 0.4; assert not d.check_watchdog()
    now["t"] = 0.6; assert d.check_watchdog() and d.safe and d.stats.watchdog_trips == 1
    assert not d.check_watchdog()


def test_udp_backend_delivers_valid_frames_to_a_receiver():
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); srv.bind(("127.0.0.1", 0)); srv.settimeout(2.0)
    got = []
    def rx():
        for _ in range(3):
            got.append(unpack_frame(srv.recvfrom(256)[0]))
    th = threading.Thread(target=rx); th.start()
    d = AnalogOutputDriver(UdpBackend("127.0.0.1", srv.getsockname()[1], operation_mode="CLOSED_LOOP"))
    for k in range(3):
        assert d.update({"Va": 1e5 * k})
    th.join(); srv.close(); d.close()
    assert [g[0] for g in got] == [0, 1, 2] and all(g[1] == 16 for g in got) and got[2][2][0] > got[1][2][0] > 0


def test_file_backend_captures_volts(tmp_path):
    p = tmp_path / "cap.csv"
    d = AnalogOutputDriver(FileBackend(str(p)))
    d.update({"Va": 1e5}); d.close()
    lines = p.read_text().splitlines()
    assert lines[0].startswith("seq,CH01_V") and len(lines) == 2 and float(lines[1].split(",")[1]) > 0


def test_fixed_step_loop_counts_overruns_and_runs_the_exact_number_of_steps():
    clk = {"t": 0.0}
    def sleep(dt): clk["t"] += dt
    seen = []
    def source(k, t):
        if k == 3: clk["t"] += 0.05                                          # one slow step: 2.5 periods late
        return k
    lp = FixedStepLoop(0.02, source, lambda k, v: seen.append((k, v)), sleep=sleep, clock=lambda: clk["t"])
    st = lp.run(8)
    assert st.steps == 8 and seen == [(k, k) for k in range(8)] and st.overruns >= 1 and st.max_lateness_s >= 0.03 - 1e-9
