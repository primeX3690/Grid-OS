"""V4 layer 1: IEC 60870-5-104, Protocol Adaptation Layer, zonal twin + DER gateway."""
import math
import socket
import struct
import time
import xml.etree.ElementTree as ET

import pytest
from hypothesis import given, settings, strategies as st

from gridos.l1_twin import dnp3, iec104 as i4, iec61850
from gridos.l1_twin.modbus_tcp import ModbusTcpClient, ModbusTcpServer
from gridos.l1_twin.pal import (CommandGate, CommandRejected, Dnp3Adapter, GooseAdapter, Iec104Adapter, ModbusAdapter, PointMap, Quality)
from gridos.l1_twin.zone_twin import Der, Feeder, ZonalTwin


# ---------------------------------------------------------------------------------------------------------------- IEC 104 codec
def test_standard_frames_are_byte_exact():
    assert i4.encode_apdu(i4.UFrame(i4.STARTDT_ACT)).hex() == "680407000000"
    assert i4.encode_apdu(i4.UFrame(i4.STARTDT_CON)).hex() == "68040b000000"
    assert i4.encode_apdu(i4.UFrame(i4.TESTFR_ACT)).hex() == "680443000000"
    ic = i4.IFrame(0, 0, i4.Asdu(i4.C_IC_NA_1, i4.COT_ACT, 1, [i4.InfoObject(0, qualifier=20)]))
    assert i4.encode_apdu(ic).hex() == "680e0000000064010600010000000014"          # station interrogation, CA 1, QOI 20
    assert i4.decode_apdu(bytes.fromhex("680e0000000064010600010000000014")) == ic


def test_every_supported_type_roundtrips():
    cases = [
        i4.Asdu(i4.M_SP_NA_1, i4.COT_SPONT, 7, [i4.InfoObject(100, True, i4.IV)]),
        i4.Asdu(i4.M_DP_NA_1, i4.COT_SPONT, 7, [i4.InfoObject(101, 2)]),
        i4.Asdu(i4.M_ME_NA_1, i4.COT_PERIODIC, 7, [i4.InfoObject(200, -0.5)]),
        i4.Asdu(i4.M_ME_NB_1, i4.COT_PERIODIC, 7, [i4.InfoObject(201, -1234, i4.NT)]),
        i4.Asdu(i4.M_ME_NC_1, i4.COT_SPONT, 7, [i4.InfoObject(202, 49.98, 0), i4.InfoObject(210, 230.5)]),
        i4.Asdu(i4.M_ME_NC_1, i4.COT_INTROGEN, 7, [i4.InfoObject(300 + k, 1.0 + k) for k in range(5)], sq=True),
        i4.Asdu(i4.M_SP_TB_1, i4.COT_SPONT, 7, [i4.InfoObject(102, False, 0, 1_700_000_000.123)]),
        i4.Asdu(i4.M_ME_TF_1, i4.COT_SPONT, 7, [i4.InfoObject(203, 3.25, 0, 1_700_000_000.5)]),
        i4.Asdu(i4.C_SC_NA_1, i4.COT_ACT, 7, [i4.InfoObject(400, True, select=True, qualifier=1)], test=True, originator=3),
        i4.Asdu(i4.C_DC_NA_1, i4.COT_ACT, 7, [i4.InfoObject(401, 2)]),
        i4.Asdu(i4.C_SE_NC_1, i4.COT_ACT, 7, [i4.InfoObject(402, 12.5, select=True)]),
        i4.Asdu(i4.C_CS_NA_1, i4.COT_ACT, 7, [i4.InfoObject(0, time=1_700_000_000.0)]),
    ]
    for a in cases:
        d = i4.decode_apdu(i4.encode_apdu(i4.IFrame(5, 9, a)))
        assert (d.ns, d.nr) == (5, 9)
        back = d.asdu
        assert (back.type_id, back.cot, back.common_addr, back.sq, back.negative, back.test, back.originator) == (a.type_id, a.cot, a.common_addr, a.sq, a.negative, a.test, a.originator)
        for x, y in zip(a.objects, back.objects):
            assert x.ioa == y.ioa and x.select == y.select and x.qualifier == y.qualifier
            assert (x.value == pytest.approx(y.value, abs=1e-6)) and x.quality == y.quality
            if x.time is not None:
                assert y.time == pytest.approx(x.time, abs=0.002)


def test_malformed_frames_are_rejected_with_the_protocol_error():
    good = i4.encode_apdu(i4.IFrame(0, 0, i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(1, 1.0)])))
    for bad in (good[:-1], good + b"\x00", b"\x69" + good[1:], bytes([0x68, 3, 7, 0, 0]), good[:1] + b"\x20" + good[2:], bytes.fromhex("680407000100"), bytes.fromhex("680403000000")):
        with pytest.raises(i4.Iec104Error):
            i4.decode_apdu(bad)
    with pytest.raises(i4.Iec104Error):
        i4.encode_asdu(i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(1, 1.0), i4.InfoObject(5, 2.0)], sq=True))       # SQ needs consecutive IOAs
    with pytest.raises(i4.Iec104Error):
        i4.encode_asdu(i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(k, 1.0) for k in range(60)]))                    # > 249 octets


@settings(max_examples=400, deadline=None)
@given(st.binary(max_size=300))
def test_decoder_never_raises_anything_but_the_protocol_error(data):
    try:
        i4.decode_apdu(data)
    except i4.Iec104Error:
        pass


@settings(max_examples=200, deadline=None)
@given(st.binary(min_size=0, max_size=64).map(lambda b: b.replace(b"\x68", b"\x00")), st.integers(1, 5))
def test_splitter_resynchronises_after_noise_without_start_octets(noise, n):
    frame = i4.encode_apdu(i4.UFrame(i4.TESTFR_ACT))
    sp = i4.FrameSplitter()
    out = []
    for chunk in (noise, frame * n):                       # garbage, then n valid frames, delivered one octet at a time
        for k in range(len(chunk)):
            out += sp.feed(chunk[k:k + 1])
    assert out == [frame] * n


@settings(max_examples=200, deadline=None)
@given(st.binary(min_size=0, max_size=64))
def test_splitter_recovers_even_when_noise_contains_a_false_start_octet(noise):
    frame = i4.encode_apdu(i4.UFrame(i4.TESTFR_ACT))
    sp = i4.FrameSplitter()
    out = []
    for chunk in (noise, frame * 60):                      # a bogus 0x68+length can swallow up to 255 octets; more traffic flushes it
        for k in range(len(chunk)):
            out += sp.feed(chunk[k:k + 1])
    assert out[-1] == frame and all(o == frame or i4.decode_apdu(o) for o in out)


# ---------------------------------------------------------------------------------------------------------------- link + stations
def _pair():
    box = {}
    m = i4.Link(lambda b: box["o"].receive(b), operation_mode="CLOSED_LOOP")
    o = i4.Link(lambda b: m.receive(b))
    box["o"] = o
    return m, o


def test_startdt_required_and_sequence_numbers_validated():
    m, o = _pair()
    with pytest.raises(i4.LinkError):
        m.send_asdu(i4.Asdu(i4.M_SP_NA_1, 3, 1, [i4.InfoObject(1, True)]))           # before STARTDT
    m.startdt()
    assert m.active and o.active
    got = []
    o.on_asdu = got.append
    for k in range(20):
        m.send_asdu(i4.Asdu(i4.M_SP_NA_1, 3, 1, [i4.InfoObject(k, True)]))
        if k == 7:
            pass
    assert len(got) == 20 and o.vr == 20
    with pytest.raises(i4.LinkError, match="sequence error"):
        o.receive(i4.encode_apdu(i4.IFrame(99, 0, i4.Asdu(i4.M_SP_NA_1, 3, 1, [i4.InfoObject(1, True)]))))
    with pytest.raises(i4.LinkError, match="never sent"):
        o.receive(i4.encode_apdu(i4.IFrame(20, 5000, i4.Asdu(i4.M_SP_NA_1, 3, 1, [i4.InfoObject(1, True)]))))


def test_receiver_acknowledges_with_s_frames_and_k_window_blocks_a_silent_peer():
    sent = []
    a = i4.Link(sent.append)
    a.active = True
    for _ in range(i4.K_WINDOW):
        a.send_asdu(i4.Asdu(i4.M_SP_NA_1, 3, 1, [i4.InfoObject(1, True)]))
    with pytest.raises(i4.LinkError, match="k window"):
        a.send_asdu(i4.Asdu(i4.M_SP_NA_1, 3, 1, [i4.InfoObject(1, True)]))
    a.receive(i4.encode_apdu(i4.SFrame(i4.K_WINDOW)))                                  # peer acknowledges everything
    a.send_asdu(i4.Asdu(i4.M_SP_NA_1, 3, 1, [i4.InfoObject(1, True)]))
    m, o = _pair()
    m.startdt()
    s_before = 0
    log = []
    orig = o.send
    o.send = lambda b: (log.append(b), orig(b))
    for k in range(i4.W_WINDOW):
        m.send_asdu(i4.Asdu(i4.M_SP_NA_1, 3, 1, [i4.InfoObject(k, True)]))
    assert any(isinstance(i4.decode_apdu(b), i4.SFrame) for b in log), s_before


def _station():
    m, o = _pair()
    ran = []
    out = i4.Outstation(1, o, on_command=lambda ioa, v: ran.append((ioa, v)) or True, operation_mode="CLOSED_LOOP")
    out.add(i4.Point(100, i4.M_SP_NA_1, True))
    out.add(i4.Point(200, i4.M_ME_NC_1, 49.98, deadband=0.05))
    out.add(i4.Point(300, i4.M_ME_NC_1, 0.0))
    out.add(i4.Point(301, i4.C_SE_NC_1 if False else i4.M_ME_NC_1, 0.0))
    master = i4.Master(1, m)
    m.startdt()
    return master, out, ran


def test_station_interrogation_returns_every_point_and_terminates():
    master, out, _ = _station()
    master.interrogate()
    assert {100, 200, 300, 301} <= set(master.values)
    assert master.values[200].value == pytest.approx(49.98, rel=1e-6)
    assert [(a.cot, a.negative) for a in master.confirmations] == [(i4.COT_ACTCON, False), (i4.COT_ACTTERM, False)]


def test_spontaneous_reports_respect_the_deadband():
    master, out, _ = _station()
    assert out.update(200, 49.98 + 0.01) is True          # first report always goes (no previous value sent)
    assert out.update(200, 49.99) is False                # within 0.05
    assert out.update(200, 50.10) is True
    assert master.values[200].value == pytest.approx(50.10, rel=1e-6)


def test_commands_require_select_then_matching_execute():
    master, out, ran = _station()
    master.command(i4.C_SE_NC_1, 300, 12.5, select=False)          # execute without select
    assert master.confirmations[-1].negative and not ran
    master.command(i4.C_SE_NC_1, 300, 12.5, select=True)
    assert not master.confirmations[-1].negative
    master.command(i4.C_SE_NC_1, 300, 13.0, select=False)          # different value than selected
    assert master.confirmations[-1].negative and not ran
    master.command(i4.C_SE_NC_1, 300, 12.5, select=True)
    master.command(i4.C_SE_NC_1, 300, 12.5, select=False)
    assert ran == [(300, 12.5)]
    master.command(i4.C_SE_NC_1, 999, 1.0, select=True)            # unknown IOA
    assert master.confirmations[-1].cot == i4.COT_UNKNOWN_IOA and master.confirmations[-1].negative


def test_select_expires():
    m, o = _pair()
    t = [0.0]
    ran = []
    out = i4.Outstation(1, o, on_command=lambda i, v: ran.append(v) or True, select_timeout_s=5.0, now=lambda: t[0], operation_mode="CLOSED_LOOP")
    out.add(i4.Point(300, i4.M_ME_NC_1, 0.0))
    master = i4.Master(1, m)
    m.startdt()
    master.command(i4.C_SE_NC_1, 300, 1.0, True)
    t[0] = 6.0
    master.command(i4.C_SE_NC_1, 300, 1.0, False)
    assert not ran and master.confirmations[-1].negative


def test_tcp_roundtrip_interrogation():
    srv = i4.TcpStation(1)
    try:
        s = socket.create_connection((srv.host, srv.port), timeout=3)
        s.sendall(i4.encode_apdu(i4.UFrame(i4.STARTDT_ACT)))
        assert srv.ready.wait(2)
        srv.outstation.add(i4.Point(100, i4.M_ME_NC_1, 3.5))
        sp = i4.FrameSplitter()
        got = []
        deadline = time.time() + 3
        while not any(isinstance(f, i4.UFrame) for f in got) and time.time() < deadline:
            got += [i4.decode_apdu(r) for r in sp.feed(s.recv(4096))]
        assert i4.UFrame(i4.STARTDT_CON) in got
        s.sendall(i4.encode_apdu(i4.IFrame(0, 0, i4.Asdu(i4.C_IC_NA_1, i4.COT_ACT, 1, [i4.InfoObject(0, qualifier=20)]))))
        asdus = []
        while len(asdus) < 3 and time.time() < deadline:
            asdus += [f.asdu for f in (i4.decode_apdu(r) for r in sp.feed(s.recv(4096))) if isinstance(f, i4.IFrame)]
        assert [a.cot for a in asdus] == [i4.COT_ACTCON, i4.COT_INTROGEN, i4.COT_ACTTERM]
        assert asdus[1].objects[0].value == pytest.approx(3.5)
        s.close()
    finally:
        srv.close()


# ---------------------------------------------------------------------------------------------------------------- PAL
POINTS = """{"points": [
 {"id": "f1.p", "kind": "analog", "unit": "kW", "lo": -5000, "hi": 5000, "bindings": {
   "modbus": {"address": 10, "type": "s16", "scale": 0.1}, "dnp3": {"kind": "analog", "index": 0, "scale": 10},
   "iec61850": {"index": 0, "scale": 10}, "iec104": {"ioa": 1001}}},
 {"id": "f1.v", "kind": "analog", "unit": "pu", "lo": 0.5, "hi": 1.5, "bindings": {
   "modbus": {"address": 11, "type": "u16", "scale": 0.001}, "dnp3": {"kind": "analog", "index": 1, "scale": 1000},
   "iec61850": {"index": 1, "scale": 1000}, "iec104": {"ioa": 1002}}},
 {"id": "f1.brk", "kind": "binary", "writable": true, "min_interval_s": 1.0, "bindings": {
   "modbus": {"address": 20, "type": "u16"}, "dnp3": {"kind": "binary", "index": 0},
   "iec61850": {"index": 2}, "iec104": {"ioa": 1003}}},
 {"id": "der1.p_sp", "kind": "analog", "unit": "kW", "writable": true, "cmd_lo": 0, "cmd_hi": 500, "max_step": 200, "bindings": {
   "modbus": {"address": 30, "type": "f32"}, "iec104": {"ioa": 2001}}}
]}"""
TRUTH = {"f1.p": 1234.5, "f1.v": 1.012, "f1.brk": True}


def _by_point(samples):
    return {s.point: s for s in samples}


def test_same_physical_state_over_four_protocols_gives_identical_canonical_samples():
    pmap = PointMap.from_json(POINTS)
    results = {}
    # Modbus over a real TCP loopback
    regs = {10: 12345, 11: 1012, 20: 1}
    srv = ModbusTcpServer(regs).start()
    try:
        c = ModbusTcpClient(srv.host, srv.port)
        got = {a: c.read_holding(a, 1)[0] for a in (10, 11, 20, 30, 31)}
        c.close()
    finally:
        srv.close()
    results["modbus"] = _by_point(ModbusAdapter(pmap).decode(got, 100.0))
    # DNP3 through the real outstation + master framing
    o = dnp3.Outstation(address=10, binaries=1, analogs=2); o.ai = [12345.0, 1012.0]; o.bi = [True]
    mst = dnp3.Master()
    resp = [r for f in mst.read_class0() for r in o.handle_bytes(f)]
    results["dnp3"] = _by_point(Dnp3Adapter(pmap).decode(mst.decode(resp), 100.0))
    # GOOSE: publish -> wire frame -> decode
    pub = iec61850.GoosePublisher("IED1/LLN0$GO$gcb1", "IED1/LLN0$DS1", "goid1")
    frame = pub.publish([12345, 1012, True], 100.0)[0]
    _, pdu = iec61850.decode_frame(frame)
    results["iec61850"] = _by_point(GooseAdapter(pmap, "IED1/LLN0$GO$gcb1").decode(pdu, 100.0))
    # IEC 104 through a link pair: station interrogation
    m, ol = _pair()
    stn = i4.Outstation(1, ol)
    stn.add(i4.Point(1001, i4.M_ME_NC_1, 1234.5)); stn.add(i4.Point(1002, i4.M_ME_NC_1, 1.012)); stn.add(i4.Point(1003, i4.M_SP_NA_1, True))
    mm = i4.Master(1, m); m.startdt(); mm.interrogate()
    a104 = i4.Asdu(i4.M_ME_NC_1, 20, 1, [mm.values[1001], mm.values[1002], mm.values[1003]])
    results["iec104"] = _by_point(Iec104Adapter(pmap).decode(a104, 100.0))
    for proto, smp in results.items():
        assert set(TRUTH) <= set(smp), proto
        assert all(s.quality is Quality.GOOD for s in smp.values()), proto
        assert smp["f1.p"].value == pytest.approx(TRUTH["f1.p"], abs=1e-3), proto
        assert smp["f1.v"].value == pytest.approx(TRUTH["f1.v"], abs=1e-6), proto
        assert smp["f1.brk"].value is True, proto


def test_quality_is_normalised_across_protocols_and_implausible_values_are_invalid():
    pmap = PointMap.from_json(POINTS)
    ad = Iec104Adapter(pmap)
    a = i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(1001, 10.0, i4.IV), i4.InfoObject(1002, 1.0, i4.NT)])
    q = {s.point: s.quality for s in ad.decode(a, 0.0)}
    assert q == {"f1.p": Quality.INVALID, "f1.v": Quality.STALE}
    assert ad.decode(i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(1002, 7.0)]), 0.0)[0].quality is Quality.INVALID     # 7 pu is implausible
    pdu = iec61850.GoosePdu("g", 100, "d", "i", 0.0, 1, 0, 1, [1, 1000, False], simulation=True)
    assert all(s.quality is Quality.SUBSTITUTED for s in GooseAdapter(pmap, "g").decode(pdu, 0.0))
    assert Dnp3Adapter(pmap).decode({"analog": [], "binary": []}, 0.0)[0].quality is Quality.INVALID                  # missing point


def test_command_gate_is_protocol_independent_and_enforced_before_any_wire():
    pmap = PointMap.from_json(POINTS)
    g = CommandGate(pmap, "CLOSED_LOOP")
    for point, value, now, why in [("f1.p", 1.0, 0, "read-only"), ("nope", 1.0, 0, "unknown"), ("der1.p_sp", 900.0, 0, "limits"), ("der1.p_sp", float("nan"), 0, "non-finite")]:
        with pytest.raises(CommandRejected, match=why if why != "limits" else "limits"):
            g.authorise(point, value, now)
    assert g.authorise("der1.p_sp", 100.0, 0.0).value == 100.0
    with pytest.raises(CommandRejected, match="max_step"):
        g.authorise("der1.p_sp", 450.0, 5.0)
    assert g.authorise("f1.brk", True, 0.0)
    with pytest.raises(CommandRejected, match="closer than"):
        g.authorise("f1.brk", False, 0.5)


def test_one_command_encodes_for_each_wire_protocol_and_actuates_the_real_peer():
    pmap = PointMap.from_json(POINTS)
    cmd = CommandGate(pmap, "CLOSED_LOOP").authorise("f1.brk", True, 0.0)
    spec = pmap.points[cmd.point]
    # Modbus (real socket): write the coil-register
    regs = {}
    srv = ModbusTcpServer(regs).start()
    try:
        c = ModbusTcpClient(srv.host, srv.port, operation_mode="CLOSED_LOOP")
        for addr, v in ModbusAdapter(pmap).encode_command(spec, cmd.value).items():
            c.write_single(addr, v)
        c.close()
    finally:
        srv.close()
    assert regs[20] == 1
    # DNP3 select-before-operate
    o = dnp3.Outstation(address=10, binaries=1, analogs=0); mst = dnp3.Master()
    crobs = Dnp3Adapter(pmap).encode_command(spec, cmd.value)
    for fc in (dnp3.FC_SELECT, dnp3.FC_OPERATE):
        [r for f in mst.operate(fc, crobs) for r in o.handle_bytes(f)]
    assert o.operations and o.operations[-1][0] == 0
    # IEC 104 select + execute through the station
    m, ol = _pair()
    done = []
    stn = i4.Outstation(1, ol, on_command=lambda ioa, v: done.append((ioa, v)) or True, operation_mode="CLOSED_LOOP")
    stn.add(i4.Point(1003, i4.M_SP_NA_1, False))
    mm = i4.Master(1, m); m.startdt()
    ad = Iec104Adapter(pmap)
    m.send_asdu(ad.encode_command(spec, cmd.value, select=True)); m.send_asdu(ad.encode_command(spec, cmd.value, select=False))
    assert done == [(1003, True)]
    # GOOSE dataset
    assert GooseAdapter(pmap, "g").encode_dataset({"f1.brk": True, "f1.p": 1234.5, "f1.v": 1.012}, 3) == [12345, 1012, True]


# ---------------------------------------------------------------------------------------------------------------- zonal twin / DER gateway
def _twin():
    pmap = PointMap.from_json(POINTS.replace('"id": "f1.p"', '"id": "f1.p"'))
    pmap2 = PointMap.from_json("""{"points": [
      {"id": "tr.p", "kind": "analog", "lo": -9999, "hi": 9999, "bindings": {"iec104": {"ioa": 1}}},
      {"id": "f1.p", "kind": "analog", "lo": -9999, "hi": 9999, "bindings": {"iec104": {"ioa": 2}}},
      {"id": "f2.p", "kind": "analog", "lo": -9999, "hi": 9999, "bindings": {"iec104": {"ioa": 3}}},
      {"id": "d1.p", "kind": "analog", "writable": true, "cmd_lo": 0, "cmd_hi": 100, "bindings": {"iec104": {"ioa": 4}}},
      {"id": "d1.q", "kind": "analog", "writable": true, "cmd_lo": -60, "cmd_hi": 60, "bindings": {"iec104": {"ioa": 5}}}]}""")
    tw = ZonalTwin("tr.p", [Feeder("F1", "f1.p"), Feeder("F2", "f2.p")], [Der("d1", "d1.p", "d1.q", 100.0)], CommandGate(pmap2, "CLOSED_LOOP"), stale_after_s=10.0)
    return tw, Iec104Adapter(pmap2)


def test_balance_check_flags_a_lying_or_missing_feeder_meter():
    tw, ad = _twin()
    mk = lambda tr, f1, f2, ts: i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(1, tr), i4.InfoObject(2, f1), i4.InfoObject(3, f2)])
    tw.ingest(ad.decode(mk(1000.0, 600.0, 400.0, 0), 0.0))
    assert tw.balance_check(1.0)["ok"]
    tw.ingest(ad.decode(mk(1000.0, 600.0, 100.0, 0), 2.0))                       # feeder 2 under-reports
    r = tw.balance_check(2.5)
    assert not r["ok"] and r["residual_kw"] == pytest.approx(300.0)
    r = tw.balance_check(30.0)                                                  # everything stale
    assert not r["ok"]


def test_invalid_samples_never_overwrite_good_state():
    tw, ad = _twin()
    tw.ingest(ad.decode(i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(2, 500.0)]), 1.0))
    tw.ingest(ad.decode(i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(2, 99.0, i4.IV)]), 2.0))
    assert tw.feeder_state("F1", 2.5).p_kw == 500.0 and tw.dropped == 1


def test_der_request_goes_through_local_rules_and_the_gate():
    tw, _ = _twin()
    cmds = tw.der_request("d1", p_kw=90.0, q_kvar=60.0, now=0.0)
    p = next(c.value for c in cmds if c.point == "d1.p"); q = next(c.value for c in cmds if c.point == "d1.q")
    assert math.hypot(p, q) <= 100.0 + 1e-9                                      # inverter apparent-power limit
    tw2, _ = _twin()
    c = tw2.der_request("d1", 50.0, None, 0.0, bus_v_pu=1.08)                    # high voltage: volt-var absorbs reactive power
    assert next(x.value for x in c if x.point == "d1.q") < 0
    tw2.ders["big"] = Der("big", "d1.p", "d1.q", 1000.0)                      # a larger inverter than the gate's command limit (100 kW)
    with pytest.raises(CommandRejected, match="limits"):
        tw2.der_request("big", 500.0, 0.0, 1.0)


# ================================================================================================= ISO 15118 (V2G smart charging) end to end
import numpy as np

from gridos.l1_twin import iso15118 as iso

V2G_SCHEDULE = {1: [iso.ScheduleEntry(0, 3600, 11000.0, -7000.0), iso.ScheduleEntry(3600, 3600, 11000.0, -7000.0), iso.ScheduleEntry(7200, 3600, 11000.0, 0.0)],
                2: [iso.ScheduleEntry(0, 10800, 3700.0, 0.0)]}
TARIFF = np.array([3, 3, 3, 3, 12, 12, 12, 12, 2, 2, 2, 2], float)            # per kWh, 15-min steps: evening peak in hour 2


def _secc(clock, max_d=7000.0, schedules=None):
    return iso.Secc("IN*GOS*E0001", schedules or V2G_SCHEDULE, evse_max_charge_w=11000.0, evse_max_discharge_w=max_d, clock=clock)


def _ev(**kw):
    a = dict(capacity_wh=60000.0, soc_pct=60.0, target_soc_pct=80.0, min_soc_pct=30.0, depart_s=10800, max_charge_w=11000.0, max_discharge_w=7000.0,
             tariff=TARIFF)
    a.update(kw)
    return iso.Evcc(**a)


def test_v2gtp_header_is_byte_exact_and_validated():
    f = iso.v2gtp_frame(b"\x80\x01", iso.PT_EXI)
    assert f == bytes([0x01, 0xFE, 0x80, 0x01, 0, 0, 0, 2, 0x80, 0x01])
    assert iso.v2gtp_parse(f) == (iso.PT_EXI, b"\x80\x01", 10) and iso.v2gtp_parse(f[:9]) is None and iso.v2gtp_parse(f[:3]) is None
    for bad in (b"\x02\xfd" + f[2:], b"\x01\xff" + f[2:]):
        with pytest.raises(iso.V2GError):
            iso.v2gtp_parse(bad)
    with pytest.raises(iso.V2GError):
        iso.v2gtp_parse(struct.pack(">BBHI", 1, 0xFE, iso.PT_EXI, 10 ** 7))       # length bomb refused before any allocation
    two = f + iso.v2gtp_frame(b"x", iso.PT_SDP_REQ)
    first = iso.v2gtp_parse(two)
    assert iso.v2gtp_parse(two[first[2]:])[:2] == (iso.PT_SDP_REQ, b"x")


def test_physical_values_and_message_xml_roundtrip_in_the_iso_namespaces():
    assert iso.PhysicalValue.of(11000.0, "W") == iso.PhysicalValue(0, "W", 11000)
    assert iso.PhysicalValue.of(-7000.0, "W").x == -7000.0 and iso.PhysicalValue.of(60000.0, "Wh").x == 60000.0
    assert iso.PhysicalValue.of(0.25, "A").multiplier == -3
    for bad in ((4, "W", 1), (0, "furlong", 1), (0, "W", 40000)):
        with pytest.raises(iso.V2GError):
            iso.PhysicalValue(*bad)
    body = {"ChargeProgress": "Start", "SAScheduleTupleID": 1, "ChargingProfile": iso.profile_to_body([{"start_s": 0, "power_w": 11000.0}, {"start_s": 900, "power_w": -7000.0}])}
    msg = iso.V2GMessage("PowerDeliveryReq", "A1B2C3D4E5F60718", body)
    xml = iso.encode_xml(msg)
    root = ET.fromstring(xml)
    assert root.tag == f"{{{iso.NS_DEF}}}V2G_Message" and root.find(f"{{{iso.NS_DEF}}}Body/{{{iso.NS_BODY}}}PowerDeliveryReq") is not None
    back = iso.decode_xml(xml)
    assert back.name == "PowerDeliveryReq" and iso.profile_from_body(back.body["ChargingProfile"]) == [{"start_s": 0, "power_w": 11000.0}, {"start_s": 900, "power_w": -7000.0}]
    sid, sch = iso.schedule_from_body(iso.schedule_to_body(1, V2G_SCHEDULE[1]))
    assert sid == 1 and sch == V2G_SCHEDULE[1]
    for bad in (b"<x/>", b"garbage", iso.encode_xml(msg).replace(b"PowerDeliveryReq", b"FlyToMoonReq")):
        with pytest.raises(iso.V2GError):
            iso.decode_xml(bad)
    with pytest.raises(iso.V2GError):
        iso.encode_xml(iso.V2GMessage("PowerDeliveryReq", "XYZ", {}))


def test_bidirectional_plan_buys_low_sells_high_and_keeps_soc_limits():
    p = iso.bidirectional_plan(V2G_SCHEDULE[1], capacity_wh=60000.0, soc_pct=60.0, target_soc_pct=80.0, min_soc_pct=30.0, depart_s=10800,
                               ev_max_charge_w=11000.0, ev_max_discharge_w=7000.0, tariff=TARIFF)
    pw = [e["power_w"] for e in p["profile"]]
    assert all(x == pytest.approx(-7000.0) for x in pw[4:8])                       # full discharge in the expensive hour
    assert min(p["soc_pct"]) >= 30.0 - 1e-6 and max(p["soc_pct"]) <= 100.0 + 1e-6 and p["soc_pct"][-1] == pytest.approx(80.0, abs=1e-6)
    assert p["shortfall_kwh"] == 0.0 and p["discharged_kwh"] == pytest.approx(7.0)
    assert iso.validate_bidirectional_profile(p["profile"], V2G_SCHEDULE[1], 11000.0, 7000.0)[0]
    flat = iso.bidirectional_plan(V2G_SCHEDULE[1], capacity_wh=60000.0, soc_pct=60.0, target_soc_pct=80.0, min_soc_pct=30.0, depart_s=10800,
                                  ev_max_charge_w=11000.0, ev_max_discharge_w=7000.0, tariff=np.full(12, 5.0), degradation_per_kwh=0.5)
    assert flat["discharged_kwh"] == 0.0                                           # no spread -> no cycling of the battery
    hungry = iso.bidirectional_plan(V2G_SCHEDULE[2], capacity_wh=60000.0, soc_pct=20.0, target_soc_pct=100.0, min_soc_pct=20.0, depart_s=10800,
                                    ev_max_charge_w=11000.0, ev_max_discharge_w=7000.0, tariff=TARIFF)
    assert hungry["discharged_kwh"] == 0.0 and hungry["shortfall_kwh"] == pytest.approx(48.0 - 3.7 * 3 * 0.92, rel=1e-6)   # reported, not hidden
    assert not iso.validate_bidirectional_profile([{"start_s": 7200, "power_w": -100.0}], V2G_SCHEDULE[1])[0]   # no discharge allowed there
    assert not iso.validate_bidirectional_profile([{"start_s": 0, "power_w": -8000.0}], V2G_SCHEDULE[1])[0]
    assert not iso.validate_bidirectional_profile([{"start_s": 0, "power_w": -6000.0}], V2G_SCHEDULE[1], None, 5000.0)[0]
    with pytest.raises(ValueError):
        iso.bidirectional_plan(V2G_SCHEDULE[1], capacity_wh=6e4, soc_pct=10.0, target_soc_pct=80.0, min_soc_pct=30.0, depart_s=10800,
                               ev_max_charge_w=1.0, ev_max_discharge_w=1.0)       # already below its own minimum SoC


def test_ocpp_discharge_limit_becomes_the_schedule_lower_bound():
    comp = {"chargingRateUnit": "W", "duration": 3600, "chargingSchedulePeriod": [{"startPeriod": 0, "limit": 11000.0, "dischargeLimit": 5000.0},
                                                                                  {"startPeriod": 1800, "limit": 7000.0}]}
    assert iso.schedule_from_ocpp(comp) == [iso.ScheduleEntry(0, 1800, 11000.0, -5000.0), iso.ScheduleEntry(1800, 1800, 7000.0, 0.0)]


def test_full_v2g_session_over_tcp_with_metering_of_charge_and_discharge():
    clk = [0.0]
    secc = _secc(lambda: clk[0])
    srv = iso.SeccTcpServer(secc).start()
    send = iso.tcp_transport("127.0.0.1", srv.port)
    try:
        def tick(i):
            clk[0] += 2700.0                                               # status polls every 45 min of simulated time
        out = _ev().run(send, status_polls=4, between=tick)
    finally:
        send.close(); srv.stop()
    assert out["bidirectional"] and out["tuple_id"] == 1
    assert [m for m, _ in out["trace"]] == ["SessionSetup", "ServiceDiscovery", "PaymentServiceSelection", "Authorization", "ChargeParameterDiscovery",
                                            "PowerDelivery", "ChargingStatus", "ChargingStatus", "ChargingStatus", "ChargingStatus", "PowerDelivery", "SessionStop"]
    prof = out["plan"]["profile"]

    def energy(t1):                                                       # what the profile says should have flowed by t1 (Wh)
        return sum(e["power_w"] * max(0.0, min(t1, e["start_s"] + 900) - e["start_s"]) / 3600.0 for e in prof)
    assert out["meter_wh"] == [round(energy(t)) for t in (0.0, 2700.0, 5400.0, 8100.0)]
    assert secc.discharged_wh == pytest.approx(7000.0) and secc.session is None and not srv.errors


def test_charger_enforces_sequence_session_and_profile_rules():
    clk = [0.0]
    secc = _secc(lambda: clk[0])
    send = iso.loopback(secc)
    sid = "00" * 8
    r = send(iso.V2GMessage("ChargeParameterDiscoveryReq", sid, {}))
    assert r.body["ResponseCode"] == "FAILED_UnknownSession"
    sid = send(iso.V2GMessage("SessionSetupReq", sid, {"EVCCID": "0A"})).session_id
    assert send(iso.V2GMessage("PowerDeliveryReq", sid, {"ChargeProgress": "Start"})).body["ResponseCode"] == "FAILED_SequenceError"
    assert secc.session is None                                            # a sequence error ends the session
    ev = _ev()
    for name, body in (("SessionSetup", {"EVCCID": "0A"}), ("ServiceDiscovery", {}), ("PaymentServiceSelection", {"SelectedPaymentOption": "ExternalPayment"}),
                       ("Authorization", {})):
        sid = send(iso.V2GMessage(name + "Req", sid, body)).session_id
    cpd = send(iso.V2GMessage("ChargeParameterDiscoveryReq", sid, {"RequestedEnergyTransferMode": "AC_BPT", "AC_EVBidirectionalParameter": ev.parameters(True)}))
    assert cpd.body["ResponseCode"] == "OK" and len(cpd.body["SAScheduleList"]["SAScheduleTuple"]) == 2
    too_much = iso.profile_to_body([{"start_s": 7200, "power_w": -3000.0}])          # discharge where the grid forbids it
    r = send(iso.V2GMessage("PowerDeliveryReq", sid, {"ChargeProgress": "Start", "SAScheduleTupleID": 1, "ChargingProfile": too_much}))
    assert r.body["ResponseCode"] == "FAILED_ChargingProfileInvalid"
    r = send(iso.V2GMessage("PowerDeliveryReq", sid, {"ChargeProgress": "Start", "SAScheduleTupleID": 9, "ChargingProfile": too_much}))
    assert r.body["ResponseCode"] == "FAILED_TariffSelectionInvalid"
    ok = iso.profile_to_body([{"start_s": 0, "power_w": -7000.0}])
    assert send(iso.V2GMessage("PowerDeliveryReq", sid, {"ChargeProgress": "Start", "SAScheduleTupleID": 1, "ChargingProfile": ok})).body["ResponseCode"] == "OK"
    clk[0] = 1800.0
    st = send(iso.V2GMessage("ChargingStatusReq", sid, {}))
    assert st.body["MeterInfo"]["MeterReading"] == -3500 and st.body["TargetPower"].x == -7000.0
    assert send(iso.V2GMessage("PowerDeliveryReq", sid, {"ChargeProgress": "Renegotiate"})).body["ResponseCode"] == "OK"
    assert send(iso.V2GMessage("ChargeParameterDiscoveryReq", sid, {"RequestedEnergyTransferMode": "AC_BPT",
                                                                     "AC_EVBidirectionalParameter": ev.parameters(True)})).body["ResponseCode"] == "OK"


def test_charge_only_charger_never_offers_or_accepts_discharge():
    clk = [0.0]
    secc = _secc(lambda: clk[0], max_d=0.0)
    out = _ev().run(iso.loopback(secc), status_polls=1)
    assert not out["bidirectional"] and all(e["power_w"] >= 0 for e in out["plan"]["profile"])
    assert secc.mode == "AC_three_phase_core" and secc.discharged_wh == 0.0
    bad = _secc(lambda: 0.0, max_d=0.0)
    send = iso.loopback(bad)
    sid = "00" * 8
    for name, body in (("SessionSetup", {}), ("ServiceDiscovery", {}), ("PaymentServiceSelection", {"SelectedPaymentOption": "ExternalPayment"}), ("Authorization", {})):
        sid = send(iso.V2GMessage(name + "Req", sid, body)).session_id
    r = send(iso.V2GMessage("ChargeParameterDiscoveryReq", sid, {"RequestedEnergyTransferMode": "AC_BPT", "AC_EVBidirectionalParameter": _ev().parameters(True)}))
    assert r.body["ResponseCode"] == "FAILED_WrongEnergyTransferMode"


def test_secc_tcp_server_survives_garbage_frames():
    secc = _secc(lambda: 0.0)
    srv = iso.SeccTcpServer(secc).start()
    try:
        for junk in (b"\x00" * 8, iso.v2gtp_frame(b"<notxml", iso.PT_XML_SIM), iso.v2gtp_frame(b"x", iso.PT_EXI)):
            with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as s:
                s.sendall(junk)
                s.settimeout(2.0)
                assert s.recv(100) == b""                                      # connection dropped, no reply
        send = iso.tcp_transport("127.0.0.1", srv.port)
        assert send(iso.V2GMessage("SessionSetupReq", "00" * 8, {"EVCCID": "0A"})).body["ResponseCode"] == "OK_NewSessionEstablished"
        send.close()
        assert len(srv.errors) == 3
    finally:
        srv.stop()
