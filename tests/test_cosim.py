import json
import time
import numpy as np
import pytest
from gridos.cosim.federate import ControlFederate, CoSimMaster, PowerFederate
from gridos.cosim.link import ReliableChannel, SimLink, UdpEndpoint, UdpImpairProxy
from gridos.cosim.protocol import Frame, FrameError, RdtReceiver, T_DATA, decode, encode


def test_frame_roundtrip_and_every_bitflip_rejected():
    f = encode(Frame(T_DATA, 1, 7, b"telemetry"))
    assert decode(f) == Frame(T_DATA, 1, 7, b"telemetry")
    for i in range(len(f)):
        bad = bytearray(f); bad[i] ^= 0x04
        with pytest.raises(FrameError):
            decode(bytes(bad))


def run_channel(n=120, **kw):
    ch = ReliableChannel(SimLink(seed=3, **kw), SimLink(loss=kw.get("loss", 0), seed=4))
    res, t = [], 0.0
    for k in range(n):
        res.append(ch.send(k, f"step{k}".encode(), t)); t += 0.5
    return ch, res


def test_exactly_once_in_order_under_loss_dup_reorder_corruption():
    ch, res = run_channel(loss=0.3, dup=0.2, reorder=0.2, corrupt=0.1)
    s = ch.stats
    assert s["exactly_once_in_order"] and s["delivered"] == 120 and not s["gaps"] and not s["failed"]
    assert [p for _, p, _ in ch.rx.delivered][:2] == [b"step0", b"step1"]
    assert s["duplicates_dropped"] > 0 and s["retransmissions"] > 0 and s["corrupt_rejected"] > 0
    assert max(r.t_delivered - 0.5 * i for i, r in enumerate(res)) < 0.5        # every step lands inside the exchange window


def test_lossless_has_no_retransmissions_and_is_deterministic():
    a, ra = run_channel(loss=0.0); b, rb = run_channel(loss=0.0)
    assert a.stats["retransmissions"] == 0
    assert [r.t_delivered for r in ra] == [r.t_delivered for r in rb]


def test_outage_is_survived_and_unrecoverable_step_is_reported_not_silent():
    ch = ReliableChannel(SimLink(outages=[(2.0, 2.4)], seed=1), SimLink(seed=2))
    res = [ch.send(k, b"x", 0.5 * k) for k in range(10)]
    assert all(r.delivered for r in res) and ch.stats["exactly_once_in_order"]
    # a step whose sender gives up (permanent blackout) must show up as a gap once later steps arrive
    ch2 = ReliableChannel(SimLink(seed=1), SimLink(seed=2), max_tries=3, rto_s=0.05, gap_timeout_s=0.3)
    ch2.fwd.outages.append((1.0, 1.4))
    r = [ch2.send(k, b"y", 0.5 * k) for k in range(8)]
    assert 2 in ch2.stats["failed"] and 2 in ch2.stats["gaps"] and r[-1].delivered and not r[2].delivered


def test_master_keeps_lockstep_under_30pct_loss():
    from gridos.sim.cascade_demo import build
    sim, ug, _, agents, _ = build(guard="none")
    pf = PowerFederate(sim, agents)
    up = ReliableChannel(SimLink(loss=0.3, dup=0.1, reorder=0.1, seed=11), SimLink(loss=0.3, seed=12), channel=0)
    down = ReliableChannel(SimLink(loss=0.3, dup=0.1, seed=13), SimLink(loss=0.3, seed=14), channel=1)
    ctl = ControlFederate(lambda tel: {"set": tel["t"]})
    applied = []
    m = CoSimMaster(up, down, 0.5, 0.45)
    st = m.run(pf, ctl, 10.0, lambda s, cmd: applied.append(cmd["set"]))
    assert st.steps == 20 and st.up_delivered == 20 and st.up_lost == 0 and st.deadline_misses == 0
    assert st.commands_applied == 20 and ctl.seen == list(range(20))                       # no skipped or repeated step
    assert up.stats["exactly_once_in_order"] and down.stats["exactly_once_in_order"]
    assert applied == sorted(applied) and abs(pf.t - 10.0) < 1e-6


def test_real_udp_sockets_with_impairing_proxy():
    a = UdpEndpoint(0, 0, 1); b = UdpEndpoint(0, 1, 0)
    pa = UdpImpairProxy(("127.0.0.1", a.port), ("127.0.0.1", b.port), loss=0.25, dup=0.1, seed=4)
    pa.start(); a.peer = b.peer = ("127.0.0.1", pa.port)
    try:
        for k in range(25):
            a.send(k, f"tel{k}".encode())
            b.send(k, f"cmd{k}".encode())
        t0 = time.monotonic()
        while time.monotonic() - t0 < 15 and (len(b.rx.delivered) < 25 or len(a.rx.delivered) < 25 or a.tx.pending or b.tx.pending):
            a.pump(); b.pump()
        assert [p for _, p, _ in b.rx.delivered] == [f"tel{k}".encode() for k in range(25)]
        assert [p for _, p, _ in a.rx.delivered] == [f"cmd{k}".encode() for k in range(25)]
        assert pa.dropped > 0 and a.tx.retransmissions + b.tx.retransmissions > 0
    finally:
        pa.stop(); a.close(); b.close()
