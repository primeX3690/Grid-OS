import random

import pytest
from gridos.cosim.arq import (T_BUNDLE, WindowedChannel, WindowedReceiver, WindowedSender, decode_bundle, decode_sack, encode_bundle, encode_sack)
from gridos.cosim.link import SimLink
from gridos.cosim.protocol import FrameError, decode
from gridos.sim.zone_study import exchange_study, exchange_study_windowed


def test_wire_roundtrip_and_rejects_garbage():
    b = encode_bundle(3, [(5, b"a"), (6, b"bcd")], fid=77)
    fid, ents = decode_bundle(decode(b))
    assert fid == 77 and ents == [(5, b"a"), (6, b"bcd")]
    f = decode(encode_sack(3, 10, 0b101, 250))
    assert decode_sack(f) == (10, 0b101, 250)
    rng = random.Random(1)
    for _ in range(300):                                   # random mutations never crash the receiver and never deliver garbage
        rx = WindowedReceiver(3)
        m = bytearray(b)
        m[rng.randrange(len(m))] ^= 1 << rng.randrange(8)
        ack, dl = rx.on_bytes(bytes(m), 0.0)
        assert dl == [] or [x[1] for x in dl] == [b"a", b"bcd"][:len(dl)]
    with pytest.raises(FrameError):
        decode_bundle(decode(encode_sack(0, 0, 0)))


def test_exactly_once_in_order_under_loss_dup_reorder_corruption():
    ch = WindowedChannel(SimLink(loss=0.3, dup=0.3, reorder=0.3, corrupt=0.1, seed=11), SimLink(loss=0.3, seed=12), bundle=4)
    for k in range(300):
        ch.send(k, f"m{k}".encode(), 0.05 * k)
    ch.flush(15.0)
    assert ch.stats["exactly_once_in_order"] and ch.stats["delivered"] + len(ch.stats["gaps"]) == 300
    assert [p for _, p, _ in ch.rx.delivered][:5] == [b"m0", b"m1", b"m2", b"m3", b"m4"]


def test_window_limits_inflight_and_queue_drains():
    tx = WindowedSender(window=4, bundle=0)
    for k in range(10):
        tx.submit(k, b"x", 0.0)
    assert len(tx.pending) == 4 and len(tx.queue) == 6


def test_fast_retransmit_beats_the_timer():
    # step 0 lost, steps 1-3 arrive -> SACK evidence triggers retransmit long before the 1 s RTO
    tx, rx = WindowedSender(init_rto_s=1.0, bundle=0, dupthresh=2), WindowedReceiver(0)
    for k in range(4):
        tx.submit(k, b"p%d" % k, 0.0)
    frames = tx.due(0.0)
    resend = []
    for fr in frames[1:]:
        ack, _ = rx.on_bytes(fr, 0.02)
        resend += tx.on_ack_bytes(ack, 0.04)
    assert tx.fast_retransmissions >= 1 and any(decode_bundle(decode(f))[1][-1][0] == 0 for f in resend)


def test_adaptive_rto_tracks_the_round_trip():
    ch = WindowedChannel(SimLink(base_delay=0.03, jitter=0.0, seed=1), SimLink(base_delay=0.03, jitter=0.0, seed=2))
    for k in range(30):
        ch.send(k, b"x", 0.1 * k)
    ch.flush(5.0)
    assert 55 <= ch.stats["srtt_ms"] <= 65 and ch.tx.rto() < 0.2


def test_loss_estimate_comes_from_frame_ids():
    ch = WindowedChannel(SimLink(loss=0.3, seed=5), SimLink(seed=6), bundle=2)
    for k in range(400):
        ch.send(k, b"x", 0.05 * k)
    ch.flush(25.0)
    assert 0.15 < ch.stats["p_loss_estimate"] < 0.45


def test_50ms_exchange_under_loss_windowed_arq_meets_deadlines_the_old_one_cannot():
    old = {r["loss"]: r for r in exchange_study(0.05)}
    new = {r["loss"]: r for r in exchange_study_windowed(0.05)}
    assert old[0.3]["deadline_miss_frac"] > 0.9                                    # documented v0.7 limit
    assert new[0.3]["deadline_miss_frac"] < 0.05 and new[0.1]["deadline_miss_frac"] < 0.03
    assert all(r["exactly_once_in_order"] and r["delivered"] == 400 and r["gaps"] == 0 for r in new.values())
    assert new[0.0]["frames_per_step"] < 1.3 and 2.5 < new[0.3]["frames_per_step"] < 6.0   # the price: bandwidth only when the link is bad


def test_without_redundancy_the_round_trip_floor_is_real():
    plain = {r["loss"]: r for r in exchange_study_windowed(0.05, max_copies=1)}
    assert plain[0.3]["deadline_miss_frac"] > 0.2                                  # ARQ alone cannot repair inside a deadline shorter than the RTT
    assert plain[0.3]["exactly_once_in_order"] and plain[0.3]["delivered"] == 400
