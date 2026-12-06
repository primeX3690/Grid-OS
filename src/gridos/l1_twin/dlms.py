"""Software-side model of the DLMS/COSEM *application association layer* (client <-> meter), Logical-Name referencing.

What is modelled (semantics, not wire-exact): ACSE-shaped AARQ/AARE and RLRQ/RLRE with application context, authentication mechanism
(none / LLS password / HLS5-GMAC), negotiated conformance + max PDU, client SAPs with an access-rights matrix (public client vs
management client), the HLS challenge/response through the Association-LN 'reply_to_HLS_authentication' method, per-client invocation
counters (replay rejection), inactivity timeout, xDLMS GET / ACTION with data-access-result codes, exception-response for service
in a wrong state. GMAC is AES-GCM with empty plaintext over SC || AK || challenge (tag truncated to 12 bytes), IV = system title || IC.
NOT modelled: HDLC/Wrapper transport (comms.py has an HDLC-style frame), glo/ded ciphering of the data APDUs, block transfer, SET,
selective access, event notification, broadcast keys. Byte layout is a simple TLV: this is NOT interoperable with a real meter and has
not been run against the DLMS UA conformance tool. Use it to study association behaviour (setup cost, replay, access control, storms).
"""
from __future__ import annotations

import hmac
import os
import struct
from dataclasses import dataclass, field

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# APDU tags (xDLMS / ACSE values)
AARQ, AARE, RLRQ, RLRE = 0x60, 0x61, 0x62, 0x63
GET_REQ, GET_RESP, ACTION_REQ, ACTION_RESP, EXC_RESP = 0xC0, 0xC4, 0xC3, 0xC7, 0xD8
# fields
T_CTX, T_MECH, T_AUTHVAL, T_USERINFO, T_TITLE, T_SAP, T_RESULT, T_DIAG = 0xA1, 0x8B, 0xAC, 0xBE, 0xA6, 0x90, 0xA2, 0xA3
MECH_NONE, MECH_LLS, MECH_HLS5 = b"\x00", b"2.16.756.5.8.2.1", b"2.16.756.5.8.2.5"
CTX_LN = b"2.16.756.5.8.1.1"                          # LN referencing, no ciphering
# data-access-result
DAR_OK, DAR_DENIED, DAR_UNDEFINED, DAR_UNAVAILABLE = 0, 3, 4, 11
# exception-response (state-error, service-error)
EXC_STATE, EXC_SERVICE = 1, 2
SAP_PUBLIC, SAP_MGMT = 16, 1
ASSOC_LN = bytes([0, 0, 40, 0, 0, 255])               # Association LN object (class 15), method 1 = reply_to_HLS_authentication


SEQ_TAGS = {AARQ, AARE, RLRQ, RLRE, GET_REQ, ACTION_REQ}


class DlmsError(Exception):
    pass


def tlv(tag: int, value: bytes) -> bytes:
    n = len(value)
    return bytes([tag]) + (bytes([n]) if n < 128 else b"\x82" + struct.pack("!H", n)) + value


def parse(data: bytes) -> dict:
    """One outer TLV whose value is a sequence of TLVs -> {'tag': t, 'f': {tag: value}}; raises DlmsError on malformed input."""
    def one(buf, i):
        if i + 2 > len(buf):
            raise DlmsError("truncated")
        t, n = buf[i], buf[i + 1]; i += 2
        if n == 0x82:
            if i + 2 > len(buf):
                raise DlmsError("truncated length")
            n = struct.unpack_from("!H", buf, i)[0]; i += 2
        elif n > 127:
            raise DlmsError("unsupported length form")
        if i + n > len(buf):
            raise DlmsError("length exceeds frame")
        return t, buf[i:i + n], i + n
    t, v, end = one(data, 0)
    if end != len(data):
        raise DlmsError("trailing bytes")
    fields, i = {}, 0
    if t in SEQ_TAGS:                                   # ACSE/request APDUs are sequences of fields; responses carry raw bytes
        while i < len(v):
            ft, fv, i = one(v, i)
            fields[ft] = fv
    return {"tag": t, "f": fields, "raw": v}


def gmac_tag(ek: bytes, system_title: bytes, ic: int, sc: int, ak: bytes, challenge: bytes) -> bytes:
    iv = system_title + struct.pack("!I", ic)
    return AESGCM(ek).encrypt(iv, b"", bytes([sc]) + ak + challenge)[-12:]


def hls_value(ek: bytes, ak: bytes, system_title: bytes, ic: int, challenge: bytes, sc: int = 0x10) -> bytes:
    """f(challenge) = SC || IC || GMAC-tag"""
    return bytes([sc]) + struct.pack("!I", ic) + gmac_tag(ek, system_title, ic, sc, ak, challenge)


@dataclass
class CosemObject:
    class_id: int
    obis: bytes
    value: object
    attr: int = 2
    read_saps: frozenset = frozenset({SAP_PUBLIC, SAP_MGMT})
    method_saps: frozenset = frozenset()
    methods: dict = field(default_factory=dict)


@dataclass
class Association:
    sap: int
    mech: bytes
    state: str = "PENDING"                 # PENDING (HLS: waiting for the response to f(StoC)) | ASSOCIATED
    stoc: bytes = b""
    ctos: bytes = b""
    client_title: bytes = b""
    last_ic: int = -1
    last_activity: float = 0.0
    max_pdu: int = 512


class MeterServer:
    """The meter side: one association at a time per client SAP (as in many meters)."""

    def __init__(self, system_title: bytes = b"MTR00001", lls_password: bytes = b"lls-secret", ek: bytes | None = None, ak: bytes | None = None,
                 inactivity_s: float = 120.0, max_pdu: int = 512, objects: list | None = None, rng=None):
        assert len(system_title) == 8
        self.title, self.password = system_title, lls_password
        self.ek, self.ak = ek or bytes(range(16)), ak or bytes(range(16, 32))
        self.inactivity_s, self.max_pdu = inactivity_s, max_pdu
        self.assoc: dict[int, Association] = {}
        self.objects = {o.obis: o for o in (objects or default_objects())}
        self.rng = rng or os.urandom
        self.server_ic = 0
        self.last_ic: dict = {}                      # highest invocation counter accepted per client system title: survives re-association
        self.log: list = []
        self.counters = {"aarq": 0, "accepted": 0, "rejected": 0, "replay_rejected": 0, "exceptions": 0, "malformed": 0, "timeouts": 0}

    # ---- helpers ----------------------------------------------------------------------------------------------------
    def _expire(self, now: float) -> None:
        for sap, a in list(self.assoc.items()):
            if now - a.last_activity > self.inactivity_s:
                del self.assoc[sap]
                self.counters["timeouts"] += 1
                self.log.append((now, "TIMEOUT", sap))

    def _exc(self, kind: int, code: int) -> bytes:
        self.counters["exceptions"] += 1
        return tlv(EXC_RESP, bytes([kind, code]))

    def _aare(self, accepted: bool, diag: int = 0, stoc: bytes = b"", mech: bytes = MECH_NONE, pdu: int = 0) -> bytes:
        f = tlv(T_CTX, CTX_LN) + tlv(T_RESULT, bytes([0 if accepted else 1])) + tlv(T_DIAG, bytes([diag])) + tlv(T_TITLE, self.title)
        if accepted:
            f += tlv(T_USERINFO, struct.pack("!BH", 6, pdu))        # dlms version 6 + negotiated max PDU
        if stoc:
            f += tlv(T_AUTHVAL, stoc)
        return tlv(AARE, f)

    # ---- entry point ------------------------------------------------------------------------------------------------
    def handle(self, data: bytes, now: float = 0.0) -> bytes | None:
        self._expire(now)
        try:
            m = parse(data)
        except DlmsError:
            self.counters["malformed"] += 1
            return None                                              # a meter silently ignores undecodable frames
        tag, f = m["tag"], m["f"]
        if tag == AARQ:
            return self._on_aarq(f, now)
        sap = f[T_SAP][0] if f.get(T_SAP) else None                       # a present-but-empty SAP field is malformed, not an error
        if T_SAP in f and sap is None:
            self.counters["malformed"] += 1
            return None
        a = self.assoc.get(sap)
        if tag == RLRQ:
            if a is None:
                return self._exc(EXC_STATE, 1)
            del self.assoc[sap]
            return tlv(RLRE, tlv(T_RESULT, b"\x00"))
        if a is None:
            return self._exc(EXC_STATE, 1)                           # service not allowed without an association
        a.last_activity = now
        if tag == ACTION_REQ:
            return self._on_action(a, f, now)
        if a.state != "ASSOCIATED":
            return self._exc(EXC_STATE, 1)
        if tag == GET_REQ:
            return self._on_get(a, f)
        return self._exc(EXC_SERVICE, 1)

    def _on_aarq(self, f: dict, now: float) -> bytes:
        self.counters["aarq"] += 1
        if T_SAP in f and not f[T_SAP]:
            self.counters["malformed"] += 1
            return self._aare(False, 2)
        sap = f[T_SAP][0] if T_SAP in f else SAP_PUBLIC
        if f.get(T_CTX) != CTX_LN:
            self.counters["rejected"] += 1
            return self._aare(False, 2)                              # application-context-name-not-supported
        mech = f.get(T_MECH, MECH_NONE)
        ui = f.get(T_USERINFO, b"")
        pdu = min(self.max_pdu, struct.unpack("!H", ui[1:3])[0]) if len(ui) >= 3 else 256
        a = Association(sap, mech, last_activity=now, max_pdu=pdu, client_title=f.get(T_TITLE, b""))
        if sap == SAP_PUBLIC:
            if mech != MECH_NONE:
                self.counters["rejected"] += 1
                return self._aare(False, 14)                         # authentication-mechanism-name-not-recognised for the public client
            a.state = "ASSOCIATED"
        elif mech == MECH_LLS:
            if not hmac.compare_digest(f.get(T_AUTHVAL, b""), self.password):
                self.counters["rejected"] += 1
                return self._aare(False, 13)                         # authentication-failure
            a.state = "ASSOCIATED"
        elif mech == MECH_HLS5:
            a.ctos = f.get(T_AUTHVAL, b"")
            if not 8 <= len(a.ctos) <= 64 or len(a.client_title) != 8:          # the system title is half of the GCM nonce: it must be exactly 8 bytes
                self.counters["rejected"] += 1
                return self._aare(False, 13)
            a.stoc = self.rng(16)
            a.state = "PENDING"
            self.assoc[sap] = a
            return self._aare(True, 0, a.stoc, mech, pdu)           # accepted-pending: the HLS exchange completes via the Association object
        else:
            self.counters["rejected"] += 1
            return self._aare(False, 14)
        self.assoc[sap] = a
        self.counters["accepted"] += 1
        return self._aare(True, 0, b"", mech, pdu)

    def _on_action(self, a: Association, f: dict, now: float) -> bytes:
        body = f.get(0xA0, b"")
        obis, arg = body[:6], body[6:]
        if obis == ASSOC_LN and a.mech == MECH_HLS5 and a.state == "PENDING":
            if len(arg) != 17:
                return self._exc(EXC_SERVICE, 1)
            sc, ic = arg[0], struct.unpack("!I", arg[1:5])[0]
            if ic <= self.last_ic.get(a.client_title, -1):
                self.counters["replay_rejected"] += 1
                del self.assoc[a.sap]
                return tlv(ACTION_RESP, bytes([DAR_DENIED]))
            expect = gmac_tag(self.ek, a.client_title, ic, sc, self.ak, a.stoc)
            if not hmac.compare_digest(arg[5:], expect):
                self.counters["rejected"] += 1
                del self.assoc[a.sap]
                return tlv(ACTION_RESP, bytes([DAR_DENIED]))
            self.last_ic[a.client_title], a.state = ic, "ASSOCIATED"
            self.server_ic += 1
            self.counters["accepted"] += 1
            return tlv(ACTION_RESP, bytes([DAR_OK]) + hls_value(self.ek, self.ak, self.title, self.server_ic, a.ctos))   # f(CtoS)
        if a.state != "ASSOCIATED":
            return self._exc(EXC_STATE, 1)
        o = self.objects.get(obis)
        if o is None:
            return tlv(ACTION_RESP, bytes([DAR_UNDEFINED]))
        if a.sap not in o.method_saps:
            return tlv(ACTION_RESP, bytes([DAR_DENIED]))
        name = arg[:1]
        fn = o.methods.get(name[0]) if name else None
        if fn is None:
            return tlv(ACTION_RESP, bytes([DAR_UNDEFINED]))
        fn(o)
        return tlv(ACTION_RESP, bytes([DAR_OK]))

    def _on_get(self, a: Association, f: dict) -> bytes:
        body = f.get(0xA0, b"")
        if len(body) != 9:
            return self._exc(EXC_SERVICE, 1)
        cls, obis, attr = struct.unpack("!H6sB", body)
        o = self.objects.get(obis)
        if o is None:
            return tlv(GET_RESP, bytes([DAR_UNDEFINED]))
        if o.class_id != cls or attr != o.attr:
            return tlv(GET_RESP, bytes([DAR_UNDEFINED if attr != o.attr else 9]))
        if a.sap not in o.read_saps:
            return tlv(GET_RESP, bytes([DAR_DENIED]))
        data = struct.pack("!d", float(o.value)) if not isinstance(o.value, bytes) else o.value
        resp = tlv(GET_RESP, bytes([DAR_OK]) + data)
        if len(resp) > a.max_pdu:
            return tlv(GET_RESP, bytes([DAR_UNAVAILABLE]))              # would need block transfer, which is not modelled
        return resp


def default_objects() -> list:
    return [
        CosemObject(8, bytes([0, 0, 1, 0, 0, 255]), 1_700_000_000.0),                                        # clock
        CosemObject(1, bytes([0, 0, 96, 1, 0, 255]), b"SN-0000001"),                                          # serial number
        CosemObject(3, bytes([1, 0, 1, 8, 0, 255]), 12345.678, read_saps=frozenset({SAP_MGMT})),              # active energy import (billing)
        CosemObject(3, bytes([1, 0, 1, 7, 0, 255]), 1500.0, read_saps=frozenset({SAP_MGMT})),                 # instantaneous active power
        CosemObject(70, bytes([0, 0, 96, 3, 10, 255]), 1.0, method_saps=frozenset({SAP_MGMT}), read_saps=frozenset({SAP_MGMT}),
                    methods={1: lambda o: setattr(o, "value", 0.0), 2: lambda o: setattr(o, "value", 1.0)}), # disconnect control: 1 = disconnect, 2 = reconnect
    ]


class MeterClient:
    """Head-end side. `transport(bytes) -> bytes|None` may drop frames (returns None)."""

    def __init__(self, transport, sap: int = SAP_MGMT, mech: bytes = MECH_HLS5, password: bytes = b"lls-secret", ek: bytes | None = None,
                 ak: bytes | None = None, title: bytes = b"HES00001", max_pdu: int = 512, rng=None):
        self.tx, self.sap, self.mech, self.password = transport, sap, mech, password
        self.ek, self.ak = ek or bytes(range(16)), ak or bytes(range(16, 32))
        self.title, self.max_pdu, self.rng = title, max_pdu, rng or os.urandom
        self.ic = 0
        self.associated = False
        self.exchanges = 0
        self.server_title = b""
        self.neg_pdu = 0

    def _call(self, apdu: bytes) -> dict | None:
        self.exchanges += 1
        r = self.tx(apdu)
        if r is None:
            return None
        try:
            return parse(r)
        except DlmsError:
            return None

    def associate(self) -> str:
        """Returns 'OK' | 'TIMEOUT' | 'REJECTED:<diag>' | 'AUTH_FAILED'."""
        ctos = self.rng(16) if self.mech == MECH_HLS5 else b""
        f = tlv(T_CTX, CTX_LN) + tlv(T_SAP, bytes([self.sap])) + tlv(T_MECH, self.mech) + tlv(T_TITLE, self.title) + tlv(T_USERINFO, struct.pack("!BH", 6, self.max_pdu))
        if self.mech == MECH_LLS:
            f += tlv(T_AUTHVAL, self.password)
        elif self.mech == MECH_HLS5:
            f += tlv(T_AUTHVAL, ctos)
        r = self._call(tlv(AARQ, f))
        if r is None:
            return "TIMEOUT"
        if r["tag"] != AARE:
            return "REJECTED:exception"
        if r["f"].get(T_RESULT, b"\x01")[0] != 0:
            return f"REJECTED:{r['f'].get(T_DIAG, b'?')[0]}"
        self.server_title = r["f"].get(T_TITLE, b"")
        ui = r["f"].get(T_USERINFO, b"")
        self.neg_pdu = struct.unpack("!H", ui[1:3])[0] if len(ui) >= 3 else 0
        if self.mech == MECH_HLS5:
            stoc = r["f"].get(T_AUTHVAL, b"")
            self.ic += 1
            arg = hls_value(self.ek, self.ak, self.title, self.ic, stoc)
            r2 = self._call(tlv(ACTION_REQ, tlv(T_SAP, bytes([self.sap])) + tlv(0xA0, ASSOC_LN + arg)))
            if r2 is None:
                return "TIMEOUT"
            raw = r2["raw"]
            if r2["tag"] != ACTION_RESP or not raw or raw[0] != DAR_OK or len(raw) != 18:
                return "AUTH_FAILED"
            sc, sic, tag = raw[1], struct.unpack("!I", raw[2:6])[0], raw[6:]
            if not hmac.compare_digest(tag, gmac_tag(self.ek, self.server_title, sic, sc, self.ak, ctos)):
                return "AUTH_FAILED"                       # the meter failed to prove it knows the keys (mutual authentication)
        self.associated = True
        return "OK"

    def get(self, cls: int, obis: bytes, attr: int = 2):
        """-> (data_access_result, data) | ('EXC', (kind, code)) | None on loss"""
        r = self._call(tlv(GET_REQ, tlv(T_SAP, bytes([self.sap])) + tlv(0xA0, struct.pack("!H6sB", cls, obis, attr))))
        if r is None:
            return None
        if r["tag"] == EXC_RESP:
            return ("EXC", tuple(r["raw"][:2]))
        return (r["raw"][0], r["raw"][1:])

    def action(self, cls: int, obis: bytes, method: int):
        r = self._call(tlv(ACTION_REQ, tlv(T_SAP, bytes([self.sap])) + tlv(0xA0, obis + bytes([method]))))
        if r is None:
            return None
        return ("EXC", tuple(r["raw"][:2])) if r["tag"] == EXC_RESP else r["raw"][0]

    def release(self) -> bool:
        r = self._call(tlv(RLRQ, tlv(T_SAP, bytes([self.sap]))))
        self.associated = False
        return r is not None and r["tag"] == RLRE
