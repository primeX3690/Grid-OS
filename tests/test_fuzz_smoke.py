import struct
from pathlib import Path

import pytest

from gridos.sim import comms as C
from gridos.sim import fuzz, fuzz_targets as T

CORPUS = Path(__file__).parent / "fuzz_corpus"


@pytest.mark.parametrize("name", sorted(T.ALL))
def test_target_survives_a_black_box_fuzz_budget(name):
    r = fuzz.run(T.ALL[name](), iterations=4000, seed=7)
    assert r.findings == [], r.findings[:2]


@pytest.mark.parametrize("name", sorted(T.ALL))
def test_regression_corpus_replays_cleanly(name):
    tgt = T.ALL[name]()
    for f in sorted((CORPUS / name).glob("*")) if (CORPUS / name).exists() else []:
        try:
            tgt.fn(f.read_bytes())
        except tgt.allowed:
            pass


def _v06_decode(frame: bytes):                                   # the v0.6 decoder, kept to prove the fuzzer would have found its bug
    if len(frame) < 8 or frame[0] != C.FLAG or frame[-1] != C.FLAG:
        raise C.FrameError("framing")
    body, crc = frame[1:-3], struct.unpack("!H", frame[-3:-1])[0]
    if C.crc16_x25(body) != crc:
        raise C.FrameError("crc")
    length, meter_id, seq = struct.unpack_from("!HHB", body)
    if length != len(body):
        raise C.FrameError("length")
    return struct.unpack_from("!H6sBf", body, 5)


def test_the_fuzzer_is_sensitive_it_finds_the_v06_short_frame_bug():
    old = fuzz.Target("v06_hdlc", _v06_decode, T.t_hdlc().seeds, (C.FrameError,), T._crc_hdlc)
    assert fuzz.run(old, iterations=40000, seed=1).findings


def test_v07_rejects_a_crc_valid_short_frame():
    body = struct.pack("!HHB", 7, 1, 0) + b"ab"
    frame = bytes([C.FLAG]) + body + struct.pack("!H", C.crc16_x25(body)) + bytes([C.FLAG])
    with pytest.raises(C.FrameError):
        C.decode_read_response(frame)


def test_dlms_empty_sap_and_short_system_title_do_not_crash_the_meter():
    from gridos.l1_twin import dlms as D
    srv = D.MeterServer()
    assert srv.handle(D.tlv(D.GET_REQ, D.tlv(D.T_SAP, b"") + D.tlv(0xA0, b"x" * 9)), 0.0) is None
    r = srv.handle(D.tlv(D.AARQ, D.tlv(D.T_CTX, D.CTX_LN) + D.tlv(D.T_SAP, b"") + D.tlv(D.T_MECH, D.MECH_NONE)), 0.0)
    assert D.parse(r)["f"][D.T_RESULT] == b"\x01"
    r = srv.handle(D.tlv(D.AARQ, D.tlv(D.T_CTX, D.CTX_LN) + D.tlv(D.T_SAP, b"\x01") + D.tlv(D.T_MECH, D.MECH_HLS5) + D.tlv(D.T_TITLE, b"x") + D.tlv(D.T_AUTHVAL, b"c" * 16)), 0.0)
    assert D.parse(r)["f"][D.T_RESULT] == b"\x01"                   # a 1-byte system title would have made AES-GCM raise
