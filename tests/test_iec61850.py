import socket
import time

import pytest
from hypothesis import given, settings, strategies as st

from gridos.l1_twin import iec61850 as I

LIB_FRAME = bytes.fromhex(
    "010ccd01000100000000000088b8100000710000000061678017475249444f534c44302f4c4c4e3024474f246763623031810207d08216475249444f534c44302f4c4c4e3024474f4f"
    "534544538305474f49443184086ae6982ccc08310a8501018601008701008801038901008a0103ab0d830101870508414800008501f9")           # produced by libiec61850's GoosePublisher


def pdu(**kw):
    d = dict(gocb_ref="IED/LLN0$GO$g1", ttl_ms=2000, dat_set="IED/LLN0$DS", go_id="G1", t=1.7e9, st_num=1, sq_num=0, conf_rev=1, values=[True, 12.5, -7])
    d.update(kw)
    return I.GoosePdu(**d)


def test_a_frame_from_libiec61850_decodes_and_re_encodes_byte_for_byte():
    h, p = I.decode_frame(LIB_FRAME)
    assert (h["appid"], p.gocb_ref, p.go_id, p.conf_rev, p.st_num, p.sq_num, p.ttl_ms) == (0x1000, "GRIDOSLD0/LLN0$GO$gcb01", "GOID1", 3, 1, 0, 2000)
    assert p.values == [True, 12.5, -7]
    assert I.encode_frame(p, 0x1000, tagged=False) == LIB_FRAME


@given(st.lists(st.one_of(st.booleans(), st.integers(-2**31, 2**31 - 1), st.floats(width=32, allow_nan=False, allow_infinity=False), st.text("abcXYZ_/$0123", max_size=12),
                          st.binary(max_size=10), st.builds(I.UInt, st.integers(0, 2**32 - 1))), max_size=10))
@settings(max_examples=200, deadline=None)
def test_property_encode_decode_roundtrip(vals):
    p = pdu(values=vals, st_num=5, sq_num=9)
    _, q = I.decode_frame(I.encode_frame(p))
    assert q.values == vals and (q.st_num, q.sq_num) == (5, 9)


def test_structures_bitstrings_and_utc_time():
    v = [[1, [True, 2.5]], I.BitString(b"\xa0", 5), I.UtcTime(1.7e9 + 0.25)]
    _, q = I.decode_frame(I.encode_frame(pdu(values=v)))
    assert q.values[0] == [1, [True, 2.5]] and q.values[1] == I.BitString(b"\xa0", 5) and abs(q.values[2].seconds - (1.7e9 + 0.25)) < 1e-3


@given(st.binary(max_size=200))
@settings(max_examples=400, deadline=None)
def test_property_garbage_never_crashes_the_decoder(b):
    try:
        I.decode_frame(b)
    except I.Iec61850Error:
        pass


def test_every_truncation_and_bit_flip_of_a_valid_frame_is_survived():
    for n in range(len(LIB_FRAME)):
        try:
            I.decode_frame(LIB_FRAME[:n])
        except I.Iec61850Error:
            pass
    for i in range(12, len(LIB_FRAME)):
        for bit in range(8):
            m = bytearray(LIB_FRAME); m[i] ^= 1 << bit
            try:
                I.decode_frame(bytes(m))
            except I.Iec61850Error:
                pass


def test_publisher_retransmission_schedule_and_time_allowed_to_live():
    p = I.GoosePublisher("g", "d", "id", t_min_ms=2, t_max_ms=1000)
    assert p.schedule(0, 11) == pytest.approx([0, .002, .006, .014, .030, .062, .126, .254, .510, 1.022, 2.022, 3.022][:12])
    f0 = p.publish([True], 100.0)
    assert len(f0) == 1 and p.publish([True], 100.001) == []                         # no change, no new state
    assert p.poll(100.001) == []
    f1 = p.poll(100.0021)
    _, a = I.decode_frame(f0[0]); _, b = I.decode_frame(f1[0])
    assert (a.st_num, a.sq_num, b.st_num, b.sq_num) == (1, 0, 1, 1) and a.ttl_ms == 8 and b.ttl_ms == 16        # TAL = 2 x next interval
    f2 = p.publish([False], 100.01)
    _, c = I.decode_frame(f2[0])
    assert (c.st_num, c.sq_num) == (2, 0)                                           # a change resets sqNum and returns to the fast interval


def test_subscriber_classifies_every_situation():
    pub = I.GoosePublisher("g", "d", "id", conf_rev=2, appid=0x1000)
    sub = I.GooseSubscriber("g", appid=0x1000, conf_rev=2)
    f = pub.publish([True], 0.0)[0]
    assert sub.receive(f, 0.0) == "NEW_STATE" and sub.valid
    assert sub.receive(f, 0.0001) == "DUPLICATE"
    f1 = pub.poll(0.0021)[0]; f2 = pub.poll(0.0061)[0]; f3 = pub.poll(0.0141)[0]
    assert sub.receive(f1, 0.0021) == "RETRANSMIT"
    assert sub.receive(f3, 0.0141) == "LOST_FRAMES" and sub.counts["lost_frames"] == 1       # f2 never arrived
    assert sub.receive(f2, 0.015) == "STALE"
    g = pub.publish([False], 0.02)[0]
    assert sub.receive(g, 0.02) == "NEW_STATE" and sub.values == [False]
    assert sub.receive(f1, 0.021) == "STALE"                                                  # an old state cannot be replayed into a live subscription
    other = I.GoosePublisher("other", "d", "id", appid=0x1000).publish([True], 0.0)[0]
    assert sub.receive(other, 0.03) == "IGNORED" and sub.receive(b"\x00" * 40, 0.03) == "MALFORMED"
    badrev = I.GoosePublisher("g", "d", "id", conf_rev=9, appid=0x1000).publish([True], 0.0)[0]
    assert sub.receive(badrev, 0.03) == "CONFREV_MISMATCH" and not sub.valid


def test_subscriber_timeout_and_restart_recovery():
    pub = I.GoosePublisher("g", "d", "id")
    sub = I.GooseSubscriber("g")
    sub.receive(pub.publish([1], 0.0)[0], 0.0)
    assert sub.check(0.004) and not sub.check(0.5) and sub.counts["timeout"] == 1
    fresh = I.GoosePublisher("g", "d", "id").publish([1], 10.0)[0]                          # publisher rebooted: stNum starts again at 1
    assert sub.receive(fresh, 10.0) in ("NEW_STATE", "RESTART") and sub.valid


def test_simulation_frames_are_ignored_unless_enabled():
    sim = I.encode_frame(pdu(simulation=True))
    assert I.GooseSubscriber("IED/LLN0$GO$g1").receive(sim, 0.0) == "SIMULATION"
    assert I.GooseSubscriber("IED/LLN0$GO$g1", accept_simulation=True).receive(sim, 0.0) == "NEW_STATE"


# ---------------------------------------------------------------- independent oracle: libiec61850
needs_lib = pytest.mark.skipif(not I.have_libiec61850(), reason="pyiec61850 (libiec61850 bindings) not installed")


def _raw_lo():
    try:
        s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x88B8)); s.bind(("lo", 0)); return s
    except (AttributeError, PermissionError, OSError):
        return None


@needs_lib
def test_libiec61850_goose_receiver_parses_a_frame_encoded_here():
    import pyiec61850 as iec
    s = _raw_lo()
    if s is None:
        pytest.skip("no raw socket on loopback")
    rcv = iec.GooseReceiver_create(); iec.GooseReceiver_setInterfaceId(rcv, "lo")
    sub = iec.GooseSubscriber_create("GRIDOSLD0/LLN0$GO$gcb01", None)
    iec.GooseSubscriber_setAppId(sub, 0x1000)
    iec.GooseReceiver_addSubscriber(rcv, sub); iec.GooseReceiver_start(rcv)
    try:
        time.sleep(0.3)
        pub = I.GoosePublisher("GRIDOSLD0/LLN0$GO$gcb01", "GRIDOSLD0/LLN0$GOOSEDS", "GOID9", conf_rev=7, appid=0x1000)
        s2 = socket.socket(socket.AF_PACKET, socket.SOCK_RAW); s2.bind(("lo", 0))
        s2.send(pub.publish([True, 12.5, -7], time.time())[0]); time.sleep(0.3)
        assert iec.GooseSubscriber_getStNum(sub) == 1 and iec.GooseSubscriber_getConfRev(sub) == 7 and iec.GooseSubscriber_getGoId(sub) == "GOID9"
        v = iec.GooseSubscriber_getDataSetValues(sub)
        assert iec.MmsValue_getBoolean(iec.MmsValue_getElement(v, 0)) is True
        assert iec.MmsValue_toFloat(iec.MmsValue_getElement(v, 1)) == 12.5 and iec.MmsValue_toInt32(iec.MmsValue_getElement(v, 2)) == -7
    finally:
        iec.GooseReceiver_stop(rcv); iec.GooseReceiver_destroy(rcv)


@needs_lib
def test_real_mms_round_trip_through_the_adapter():
    srv = I.MmsServer(port=10112)
    srv.start()
    try:
        srv.update("TotW", 123.5); srv.update("Hz", 49.97)
        c = I.MmsClient(port=10112); c.connect()
        try:
            assert c.read_float(srv.ref("TotW")) == pytest.approx(123.5) and c.read_float(srv.ref("Hz")) == pytest.approx(49.97, abs=1e-4)
            srv.update("TotW", 99.0)
            assert c.read_float(srv.ref("TotW")) == pytest.approx(99.0)
            with pytest.raises(I.Iec61850Error):
                c.read_float("GRIDOSLD0/MMXU1.Nope.mag.f")
        finally:
            c.close()
    finally:
        srv.stop()
