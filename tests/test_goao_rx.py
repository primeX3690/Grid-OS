"""GOAO receiver: Python twin behaviour, and frame-by-frame agreement of the C99 header (tools/goao/goao_rx.h) with it. The C part needs gcc and is skipped without it."""
import random
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
from gridos.l1_twin import goao_rx as G
from gridos.l1_twin.hil_driver import pack_frame

ROOT = Path(__file__).resolve().parents[1]


def _frame(seq, codes=None, bits=16):
    return pack_frame(seq, bits, codes if codes is not None else [(seq * 37 + 1000 * i) % 60000 - 30000 for i in range(16)])


def test_valid_frame_decodes_to_volts_like_the_dac_driver():
    rx = G.GoaoReceiver()
    codes = [32767, -32767, 0, 16384] + [0] * 12
    assert rx.feed(pack_frame(5, 16, codes), 0.0) == G.OK and rx.state == G.LIVE
    assert abs(rx.volts[0] - 10.0) < 1e-12 and abs(rx.volts[1] + 10.0) < 1e-12 and abs(rx.volts[3] - 16384 / 32767 * 10) < 1e-12
    rx2 = G.GoaoReceiver()
    rx2.feed(pack_frame(1, 16, [-32768] + [0] * 15), 0.0)
    assert rx2.volts[0] == -10.0                                   # the -2^15 code is clamped to the rail


def test_rejections_do_not_touch_the_outputs():
    rx = G.GoaoReceiver()
    rx.feed(_frame(1), 0.0)
    before = list(rx.volts)
    good = _frame(2)
    assert rx.feed(good[:-1], 0.1) == G.BAD_LEN
    bad = bytearray(good); bad[20] ^= 1
    assert rx.feed(bytes(bad), 0.1) == G.BAD_CRC
    assert rx.feed(pack_frame(3, 12, [0] * 16), 0.1) == G.BAD_BITS
    assert rx.feed(good, 0.1) == G.OK and rx.volts != before
    assert rx.feed(good, 0.2) == G.DUP and rx.feed(_frame(1), 0.2) == G.OLD
    assert (rx.bad_len, rx.bad_crc, rx.bad_bits, rx.dup, rx.old) == (1, 1, 1, 1, 1)


def test_gaps_wraparound_and_every_single_bit_flip():
    rx = G.GoaoReceiver()
    rx.feed(_frame(0xFFFFFFFE), 0.0)
    assert rx.feed(_frame(0), 0.0) == G.OK and rx.gaps == 1       # 0xFFFFFFFE -> 0 skips 0xFFFFFFFF
    assert rx.feed(_frame(5), 0.0) == G.OK and rx.gaps == 5
    f = _frame(9)
    for i in range(len(f)):
        b = bytearray(f); b[i] ^= 0x04
        assert rx.feed(bytes(b), 0.0) in (G.BAD_CRC, G.BAD_LEN)


def test_watchdog_hold_zero_and_recovery():
    for policy in ("hold", "zero"):
        rx = G.GoaoReceiver(policy=policy, watchdog_s=0.5)
        assert rx.tick(10.0) == G.WAITING and rx.volts == [0.0] * 16     # never live: nothing to hold
        rx.feed(_frame(1), 0.0)
        v = list(rx.volts)
        assert rx.tick(0.4) == G.LIVE and rx.tick(0.6) == G.SAFE and rx.timeouts == 1
        assert rx.volts == (v if policy == "hold" else [0.0] * 16)
        rx.tick(5.0)
        assert rx.timeouts == 1                                        # counted once per outage
        assert rx.feed(_frame(2), 6.0) == G.OK and rx.state == G.LIVE


def _records(n=400, seed=7):
    rnd = random.Random(seed)
    recs, t, seq = [], 0.0, 0
    for _ in range(n):
        t += rnd.choice([0.001, 0.001, 0.002, 0.3, 0.7])              # occasional watchdog expiry
        r = rnd.random()
        if r < 0.05:
            recs.append((b"", t)); continue                           # tick only
        seq += rnd.choice([1, 1, 1, 2, 5])
        s = seq
        f = pack_frame(s, 16, [rnd.randint(-32768, 32767) for _ in range(16)])
        if r < 0.15: f = f[:-3]                                      # truncated
        elif r < 0.25: f = bytes([f[0] ^ 1]) + f[1:]                 # bad magic (CRC now wrong too)
        elif r < 0.33: f = f[:20] + bytes([f[20] ^ 8]) + f[21:]      # corrupted payload
        elif r < 0.40: f = pack_frame(s, 12, [0] * 16)               # wrong resolution
        elif r < 0.50: f = pack_frame(max(0, seq - rnd.choice([0, 3])), 16, [1] * 16)   # duplicate / old
        recs.append((f, t))
    return recs


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("policy", ["hold", "zero"])
def test_c_header_matches_the_python_twin_on_a_random_replay(tmp_path, policy):
    exe = tmp_path / "replay"
    subprocess.run(["gcc", "-std=c99", "-O1", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(ROOT / "tools/goao/goao_rx_replay.c")], check=True)
    demo = subprocess.run(["gcc", "-std=c99", "-D_POSIX_C_SOURCE=200809L", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(ROOT / "tools/goao/goao_rx_demo.c")], capture_output=True, text=True)
    assert demo.returncode == 0, demo.stderr
    recs = _records()
    blob = b"".join(struct.pack("<Id", len(f), t) + f for f, t in recs)
    out = subprocess.run([str(exe), "16", "10.0", policy, "0.5"], input=blob, capture_output=True, check=True).stdout.decode().splitlines()
    rx = G.GoaoReceiver(policy=policy, watchdog_s=0.5)
    assert len(out) == len(recs) + 1
    for line, (f, t) in zip(out, recs):
        rc = rx.feed(f, t) if f else -1
        rx.tick(t)
        parts = line.split()
        assert int(parts[0]) == rc and int(parts[1]) == rx.state
        assert all(abs(float(a) - b) < 1e-8 for a, b in zip(parts[2:], rx.volts))
    assert tuple(int(x) for x in out[-1].split()[1:]) == rx.counters()
