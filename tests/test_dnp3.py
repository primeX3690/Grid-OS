import os
import random
import socket

import pytest

from gridos.l1_twin.dnp3 import (Crob, DnpError, FC_DIRECT, FC_OPERATE, FC_SELECT, Master, Outstation, Reassembler, ST_NO_SELECT, ST_NOT_SUPPORTED,
                                 ST_SUCCESS, ST_TIMEOUT, TcpOutstation, crc16, link_frame, parse_link, segment)


def _ex(o, frames):
    r = []
    for f in frames:
        r += o.handle_bytes(f)
    return r


def test_crc16_dnp_catalogue_value():
    assert crc16(b"123456789") == 0xEA82


def test_link_roundtrip_with_multiple_blocks_and_lengths():
    for n in (0, 1, 15, 16, 17, 32, 100, 250):
        user = bytes(random.Random(n).randrange(256) for _ in range(n))
        ctrl, dst, src, u, used = parse_link(link_frame(0xC4, 10, 1, user))
        assert (ctrl, dst, src, u) == (0xC4, 10, 1, user)


def test_corrupt_crc_and_truncation():
    f = bytearray(link_frame(0xC4, 10, 1, b"hello world 0123456789"))
    g = bytearray(f); g[12] ^= 1
    with pytest.raises(DnpError):
        parse_link(bytes(g))
    h = bytearray(f); h[4] ^= 1
    with pytest.raises(DnpError):
        parse_link(bytes(h))
    assert parse_link(bytes(f[:-3])) is None


def test_class0_poll_returns_points():
    o = Outstation(10, binaries=3, analogs=2); o.ai = [49998.0, -5.0]; o.bi = [True, False, True]
    m = Master(1, 10)
    d = m.decode(_ex(o, m.read_class0()))
    assert d["binary"] == [True, False, True] and d["analog"] == [49998, -5]
    assert d["iin"][0] & 0x80                      # restart reported on the first response
    assert not (m.decode(_ex(o, m.read_class0()))["iin"][0] & 0x80)


def test_large_response_is_segmented_and_reassembled():
    o = Outstation(10, binaries=200, analogs=200); o.ai = [float(i) for i in range(200)]
    m = Master(1, 10); frames = _ex(o, m.read_class0())
    assert len(frames) > 1
    d = m.decode(frames)
    assert len(d["analog"]) == 200 and d["analog"][199] == 199


def test_select_before_operate_and_direct_operate():
    ops = []
    o = Outstation(10, binaries=4, on_operate=lambda i, c, n: (ops.append((i, c)), ST_SUCCESS)[1], operation_mode="CLOSED_LOOP")
    m = Master(1, 10)
    assert m.decode(_ex(o, m.operate(FC_OPERATE, [Crob(1, 0x43)])))["crob"][0].status == ST_NO_SELECT and ops == []
    assert m.decode(_ex(o, m.operate(FC_SELECT, [Crob(1, 0x43)])))["crob"][0].status == ST_SUCCESS
    assert m.decode(_ex(o, m.operate(FC_OPERATE, [Crob(1, 0x43)])))["crob"][0].status == ST_SUCCESS
    assert o.bi[1] is True and ops == [(1, 0x43)]
    assert m.decode(_ex(o, m.operate(FC_DIRECT, [Crob(1, 0x44)])))["crob"][0].status == ST_SUCCESS and o.bi[1] is False
    # select is single use
    assert m.decode(_ex(o, m.operate(FC_OPERATE, [Crob(1, 0x44)])))["crob"][0].status == ST_NO_SELECT


def test_select_times_out_and_bad_index_rejected():
    t = [0.0]
    o = Outstation(10, binaries=2, select_timeout_s=5.0, now=lambda: t[0]); m = Master(1, 10)
    _ex(o, m.operate(FC_SELECT, [Crob(0, 0x43)])); t[0] = 6.0
    assert m.decode(_ex(o, m.operate(FC_OPERATE, [Crob(0, 0x43)])))["crob"][0].status == ST_TIMEOUT
    assert m.decode(_ex(o, m.operate(FC_DIRECT, [Crob(9, 0x43)])))["crob"][0].status == ST_NOT_SUPPORTED


def test_unknown_function_sets_iin_and_wrong_address_is_ignored():
    o = Outstation(10, binaries=1); m = Master(1, 10)
    app = bytes([0xC1, 99])
    d = m.decode([link_frame(0xC4, 10, 1, seg) for seg in segment(app)] and _ex(o, [link_frame(0xC4, 10, 1, seg) for seg in segment(app)]))
    assert d["iin"][1] & 0x01
    assert _ex(o, [link_frame(0xC4, 77, 1, segment(app)[0])]) == []


def test_transport_sequence_gap_is_rejected():
    r = Reassembler()
    assert r.push(bytes([0x40 | 0, 1])) is None
    with pytest.raises(DnpError):
        r.push(bytes([0x80 | 5, 2]))


def test_random_garbage_never_crashes_the_outstation():
    rng = random.Random(1); o = Outstation(10, binaries=4, analogs=2)
    for _ in range(3000):
        data = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 60)))
        try:
            o.handle_bytes(data)
        except DnpError:
            pass
    valid = link_frame(0xC4, 10, 1, bytes([0xC0, 0xC1, 1, 60, 1, 6]))
    for _ in range(3000):
        b = bytearray(valid); b[rng.randrange(len(b))] = rng.randrange(256)
        try:
            o.handle_bytes(bytes(b))
        except DnpError:
            pass


def test_tcp_loopback():
    out = Outstation(10, binaries=2, analogs=1); out.ai = [7.0]; srv = TcpOutstation(out)
    try:
        s = socket.create_connection(srv.addr, timeout=2)
        for f in Master(1, 10).read_class0():
            s.sendall(f)
        parsed = parse_link(s.recv(4096))
        assert parsed is not None and parsed[3][0] & 0xC0 == 0xC0
        s.close()
    finally:
        srv.close()
