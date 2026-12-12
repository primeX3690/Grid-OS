"""IEC 60870-5-104 (telecontrol over TCP/IP): APCI/ASDU codec, link state machine, controlled station and controlling station.

Coverage (the subset used in power-system SCADA): I/S/U frames with N(S)/N(R) validation and the k/w windows; ASDU types
M_SP_NA_1 (1), M_DP_NA_1 (3), M_ME_NA_1 (9), M_ME_NB_1 (11), M_ME_NC_1 (13), M_SP_TB_1 (30), M_ME_TF_1 (36), C_SC_NA_1 (45), C_DC_NA_1 (46), C_SE_NC_1 (50),
C_IC_NA_1 (100), C_CS_NA_1 (103); CP56Time2a; station interrogation; select-before-execute for commands and set-points; spontaneous/periodic updates.
Not implemented: file transfer (120–126), counter interrogation, parameter commands, redundancy groups, TLS (IEC 62351-3). Malformed input raises `Iec104Error`, never anything else.
Verified against byte-exact examples of the standard's frames in tests/test_v4_l1.py (STARTDT/TESTFR/interrogation).
"""
from __future__ import annotations
from gridos.config import OperationMode
from gridos.l1_twin.interlock import OperationBlocked, OperationInterlock

import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

START = 0x68
MAX_ASDU = 249                      # 253 - 4 control octets
K_WINDOW, W_WINDOW = 12, 8

# type ids
M_SP_NA_1, M_DP_NA_1, M_ME_NA_1, M_ME_NB_1, M_ME_NC_1, M_SP_TB_1, M_ME_TF_1 = 1, 3, 9, 11, 13, 30, 36
C_SC_NA_1, C_DC_NA_1, C_SE_NC_1, C_IC_NA_1, C_CS_NA_1 = 45, 46, 50, 100, 103
# causes of transmission
COT_PERIODIC, COT_BACKGROUND, COT_SPONT, COT_INIT, COT_REQ, COT_ACT, COT_ACTCON, COT_DEACT, COT_DEACTCON, COT_ACTTERM, COT_INTROGEN = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20
COT_UNKNOWN_TYPE, COT_UNKNOWN_CAUSE, COT_UNKNOWN_CA, COT_UNKNOWN_IOA = 44, 45, 46, 47
# U-format function bits
STARTDT_ACT, STARTDT_CON, STOPDT_ACT, STOPDT_CON, TESTFR_ACT, TESTFR_CON = 0x07, 0x0B, 0x13, 0x23, 0x43, 0x83
# quality descriptor bits
IV, NT, SB, BL, OV = 0x80, 0x40, 0x20, 0x10, 0x01


class Iec104Error(ValueError):
    pass


# --- CP56Time2a -------------------------------------------------------------------------------------------------------------------
def cp56_encode(t: float, invalid: bool = False, summer: bool = False) -> bytes:
    g = time.gmtime(t)
    ms = g.tm_sec * 1000 + int((t - int(t)) * 1000)
    return struct.pack("<HBBBBB", ms, g.tm_min | (IV if invalid else 0), g.tm_hour | (0x80 if summer else 0), (g.tm_mday & 0x1F) | (((g.tm_wday + 1) & 7) << 5),
                       g.tm_mon & 0x0F, g.tm_year % 100)


def cp56_decode(b: bytes) -> float:
    if len(b) != 7:
        raise Iec104Error("CP56Time2a must be 7 octets")
    ms, mi, hr, dy, mo, yr = struct.unpack("<HBBBBB", b)
    if ms > 59999 or (mi & 0x3F) > 59 or (hr & 0x1F) > 23 or not 1 <= (dy & 0x1F) <= 31 or not 1 <= (mo & 0x0F) <= 12:
        raise Iec104Error("CP56Time2a field out of range")
    import calendar
    year = 2000 + (yr & 0x7F)
    return calendar.timegm((year, mo & 0x0F, dy & 0x1F, hr & 0x1F, mi & 0x3F, ms // 1000)) + (ms % 1000) / 1000.0


# --- ASDU ---------------------------------------------------------------------------------------------------------------------------
@dataclass
class InfoObject:
    ioa: int
    value: float | int | bool | tuple = 0
    quality: int = 0                 # QDS / SIQ-quality bits (IV/NT/SB/BL/OV)
    time: float | None = None
    select: bool = False             # S/E bit of command objects
    qualifier: int = 0               # QU (commands) / QL (set-point) / QOI (interrogation)


@dataclass
class Asdu:
    type_id: int
    cot: int
    common_addr: int
    objects: list[InfoObject] = field(default_factory=list)
    negative: bool = False
    test: bool = False
    originator: int = 0
    sq: bool = False


_ELEMENT = {M_SP_NA_1: 1, M_DP_NA_1: 1, M_ME_NA_1: 3, M_ME_NB_1: 3, M_ME_NC_1: 5, M_SP_TB_1: 8, M_ME_TF_1: 12, C_SC_NA_1: 1, C_DC_NA_1: 1, C_SE_NC_1: 5, C_IC_NA_1: 1, C_CS_NA_1: 7}


def _enc_obj(tid: int, o: InfoObject) -> bytes:
    q = o.quality & 0xF1
    if tid in (M_SP_NA_1, M_SP_TB_1):
        b = bytes([(1 if o.value else 0) | (o.quality & 0xF0)])
        return b + (cp56_encode(o.time or 0.0) if tid == M_SP_TB_1 else b"")
    if tid == M_DP_NA_1:
        return bytes([(int(o.value) & 3) | (o.quality & 0xF0)])
    if tid == M_ME_NA_1:
        v = max(-1.0, min(float(o.value), 32767 / 32768))
        return struct.pack("<hB", int(round(v * 32768)), q)
    if tid == M_ME_NB_1:
        return struct.pack("<hB", int(o.value), q)
    if tid in (M_ME_NC_1, M_ME_TF_1):
        return struct.pack("<fB", float(o.value), q) + (cp56_encode(o.time or 0.0) if tid == M_ME_TF_1 else b"")
    if tid == C_SC_NA_1:
        return bytes([(1 if o.value else 0) | ((o.qualifier & 0x1F) << 2) | (0x80 if o.select else 0)])
    if tid == C_DC_NA_1:
        return bytes([(int(o.value) & 3) | ((o.qualifier & 0x1F) << 2) | (0x80 if o.select else 0)])
    if tid == C_SE_NC_1:
        return struct.pack("<fB", float(o.value), (o.qualifier & 0x7F) | (0x80 if o.select else 0))
    if tid == C_IC_NA_1:
        return bytes([o.qualifier & 0xFF])
    if tid == C_CS_NA_1:
        return cp56_encode(o.time or 0.0)
    raise Iec104Error(f"unsupported type id {tid}")


def _dec_obj(tid: int, ioa: int, b: bytes) -> InfoObject:
    if tid in (M_SP_NA_1, M_SP_TB_1):
        return InfoObject(ioa, bool(b[0] & 1), b[0] & 0xF0, cp56_decode(b[1:8]) if tid == M_SP_TB_1 else None)
    if tid == M_DP_NA_1:
        return InfoObject(ioa, b[0] & 3, b[0] & 0xF0)
    if tid == M_ME_NA_1:
        return InfoObject(ioa, struct.unpack("<h", b[:2])[0] / 32768.0, b[2])
    if tid == M_ME_NB_1:
        return InfoObject(ioa, struct.unpack("<h", b[:2])[0], b[2])
    if tid in (M_ME_NC_1, M_ME_TF_1):
        return InfoObject(ioa, struct.unpack("<f", b[:4])[0], b[4], cp56_decode(b[5:12]) if tid == M_ME_TF_1 else None)
    if tid == C_SC_NA_1:
        return InfoObject(ioa, bool(b[0] & 1), 0, None, bool(b[0] & 0x80), (b[0] >> 2) & 0x1F)
    if tid == C_DC_NA_1:
        return InfoObject(ioa, b[0] & 3, 0, None, bool(b[0] & 0x80), (b[0] >> 2) & 0x1F)
    if tid == C_SE_NC_1:
        return InfoObject(ioa, struct.unpack("<f", b[:4])[0], 0, None, bool(b[4] & 0x80), b[4] & 0x7F)
    if tid == C_IC_NA_1:
        return InfoObject(ioa, 0, 0, None, False, b[0])
    if tid == C_CS_NA_1:
        return InfoObject(ioa, 0, 0, cp56_decode(b[:7]))
    raise Iec104Error(f"unsupported type id {tid}")


def encode_asdu(a: Asdu) -> bytes:
    if a.type_id not in _ELEMENT:
        raise Iec104Error(f"unsupported type id {a.type_id}")
    if not 1 <= len(a.objects) <= 127:
        raise Iec104Error("an ASDU carries 1..127 information objects")
    if not 0 <= a.common_addr <= 0xFFFF or not 0 <= a.cot <= 63 or not 0 <= a.originator <= 255:
        raise Iec104Error("address/cause out of range")
    head = struct.pack("<BBBBH", a.type_id, (0x80 if a.sq else 0) | len(a.objects), a.cot | (0x40 if a.negative else 0) | (0x80 if a.test else 0), a.originator, a.common_addr)
    body = b""
    if a.sq:
        body += a.objects[0].ioa.to_bytes(3, "little")
        for i, o in enumerate(a.objects):
            if o.ioa != a.objects[0].ioa + i:
                raise Iec104Error("SQ=1 requires consecutive information object addresses")
            body += _enc_obj(a.type_id, o)
    else:
        for o in a.objects:
            if not 0 <= o.ioa < 1 << 24:
                raise Iec104Error("IOA out of range")
            body += o.ioa.to_bytes(3, "little") + _enc_obj(a.type_id, o)
    out = head + body
    if len(out) > MAX_ASDU:
        raise Iec104Error("ASDU exceeds 249 octets")
    return out


def decode_asdu(b: bytes) -> Asdu:
    if len(b) < 6:
        raise Iec104Error("ASDU shorter than its header")
    tid, vsq, cot, org, ca = struct.unpack("<BBBBH", b[:6])
    if tid not in _ELEMENT:
        raise Iec104Error(f"unsupported type id {tid}")
    sq, n = bool(vsq & 0x80), vsq & 0x7F
    if n == 0:
        raise Iec104Error("ASDU with zero objects")
    el = _ELEMENT[tid]
    need = 6 + (3 + n * el if sq else n * (3 + el))
    if len(b) != need:
        raise Iec104Error(f"ASDU length {len(b)} does not match {n} objects of type {tid} (expected {need})")
    objs, o = [], 6
    if sq:
        base = int.from_bytes(b[o:o + 3], "little"); o += 3
        for i in range(n):
            objs.append(_dec_obj(tid, base + i, b[o:o + el])); o += el
    else:
        for _ in range(n):
            ioa = int.from_bytes(b[o:o + 3], "little"); o += 3
            objs.append(_dec_obj(tid, ioa, b[o:o + el])); o += el
    return Asdu(tid, cot & 0x3F, ca, objs, bool(cot & 0x40), bool(cot & 0x80), org, sq)


# --- APCI -----------------------------------------------------------------------------------------------------------------------------
@dataclass
class IFrame:
    ns: int
    nr: int
    asdu: Asdu


@dataclass
class SFrame:
    nr: int


@dataclass
class UFrame:
    func: int


def encode_apdu(f: IFrame | SFrame | UFrame) -> bytes:
    if isinstance(f, IFrame):
        a = encode_asdu(f.asdu)
        return bytes([START, 4 + len(a)]) + struct.pack("<HH", (f.ns & 0x7FFF) << 1, (f.nr & 0x7FFF) << 1) + a
    if isinstance(f, SFrame):
        return bytes([START, 4, 0x01, 0]) + struct.pack("<H", (f.nr & 0x7FFF) << 1)
    if f.func not in (STARTDT_ACT, STARTDT_CON, STOPDT_ACT, STOPDT_CON, TESTFR_ACT, TESTFR_CON):
        raise Iec104Error("invalid U-format function")
    return bytes([START, 4, f.func, 0, 0, 0])


def decode_apdu(b: bytes) -> IFrame | SFrame | UFrame:
    if len(b) < 6 or b[0] != START:
        raise Iec104Error("not an APDU (start octet 0x68 and >= 6 octets required)")
    if b[1] != len(b) - 2 or b[1] < 4 or b[1] > 253:
        raise Iec104Error("APDU length field does not match the frame")
    c1, c2, c3, c4 = b[2], b[3], b[4], b[5]
    if c1 & 1 == 0:
        if c3 & 1:
            raise Iec104Error("I-format receive-sequence field has its reserved bit set")
        return IFrame(((c2 << 8) | c1) >> 1, ((c4 << 8) | c3) >> 1, decode_asdu(b[6:]))
    if c1 & 3 == 1:
        if len(b) != 6 or c1 != 0x01 or c2 != 0 or c3 & 1:
            raise Iec104Error("malformed S-format")
        return SFrame(((c4 << 8) | c3) >> 1)
    if len(b) != 6 or c2 or c3 or c4 or c1 not in (STARTDT_ACT, STARTDT_CON, STOPDT_ACT, STOPDT_CON, TESTFR_ACT, TESTFR_CON):
        raise Iec104Error("malformed U-format")
    return UFrame(c1)


class FrameSplitter:
    """Reassembles APDUs from a TCP byte stream; on garbage it discards up to the next 0x68 (resynchronisation)."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.resyncs = 0

    def feed(self, data: bytes) -> list[bytes]:
        self.buf += data
        out = []
        while True:
            while self.buf and self.buf[0] != START:
                del self.buf[0]; self.resyncs += 1
            if len(self.buf) < 2:
                return out
            n = self.buf[1]
            if n < 4:                                                    # impossible length: this 0x68 was noise
                del self.buf[0]; self.resyncs += 1
                continue
            if len(self.buf) < 2 + n:
                return out
            cand = bytes(self.buf[:2 + n])
            try:
                decode_apdu(cand)
            except Iec104Error:                                          # structurally invalid: that 0x68 was noise, rescan from the next octet
                del self.buf[0]; self.resyncs += 1
                continue
            out.append(cand); del self.buf[:2 + n]


# --- link state machine -----------------------------------------------------------------------------------------------------------------
class LinkError(Exception):
    """Protocol violation that requires closing the connection (sequence error, window overrun)."""


class Link:
    """Sequence numbering, acknowledgement windows and STARTDT/TESTFR handling for one side of a connection. Transport-agnostic: `send` receives encoded APDUs."""

    def __init__(self, send: Callable[[bytes], None], k: int = K_WINDOW, w: int = W_WINDOW, *,
                 operation_mode: OperationMode | None = None) -> None:
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self.send, self.k, self.w = send, k, w
        self.vs = self.vr = self.ack = 0                 # send seq, receive seq, last N(R) received from the peer
        self.active = False
        self.unacked_rx = 0
        self.on_asdu: Callable[[Asdu], None] = lambda a: None

    def _outstanding(self) -> int:
        return (self.vs - self.ack) & 0x7FFF

    def send_asdu(self, a: Asdu) -> None:
        if a.cot == COT_ACT and a.type_id in (C_SC_NA_1, C_DC_NA_1, C_SE_NC_1, C_CS_NA_1):
            point = a.objects[0] if a.objects else None
            self._interlock.check("iec104", f"type_{a.type_id}", f"station:{a.common_addr}/{point.ioa if point else ''}",
                                  point.value if point else None)
        if not self.active:
            raise LinkError("data transfer not started (STARTDT)")
        if self._outstanding() >= self.k:
            raise LinkError("k window full: peer has not acknowledged")
        frame = encode_apdu(IFrame(self.vs, self.vr, a))
        self.vs = (self.vs + 1) & 0x7FFF                 # state first: a synchronous transport may deliver the peer's reply before send() returns
        self.unacked_rx = 0
        self.send(frame)

    def _check_nr(self, nr: int) -> None:
        if (nr - self.ack) & 0x7FFF > self._outstanding():
            raise LinkError(f"N(R)={nr} acknowledges frames that were never sent")
        self.ack = nr

    def receive(self, raw: bytes) -> None:
        try:
            f = decode_apdu(raw)
        except Iec104Error as e:
            raise LinkError(str(e)) from e
        if isinstance(f, UFrame):
            if f.func == STARTDT_ACT:
                self.active = True; self.send(encode_apdu(UFrame(STARTDT_CON)))
            elif f.func == STARTDT_CON:
                self.active = True
            elif f.func == STOPDT_ACT:
                self.active = False; self.send(encode_apdu(UFrame(STOPDT_CON)))
            elif f.func == STOPDT_CON:
                self.active = False
            elif f.func == TESTFR_ACT:
                self.send(encode_apdu(UFrame(TESTFR_CON)))
            return
        if isinstance(f, SFrame):
            self._check_nr(f.nr)
            return
        if not self.active:
            raise LinkError("I-frame received before STARTDT")
        if f.ns != self.vr:
            raise LinkError(f"sequence error: expected N(S)={self.vr}, got {f.ns}")
        self._check_nr(f.nr)
        self.vr = (self.vr + 1) & 0x7FFF
        self.unacked_rx += 1
        self.on_asdu(f.asdu)
        if self.unacked_rx >= self.w:
            self.send(encode_apdu(SFrame(self.vr)))
            self.unacked_rx = 0

    def startdt(self) -> None:
        self.send(encode_apdu(UFrame(STARTDT_ACT)))

    def testfr(self) -> None:
        self.send(encode_apdu(UFrame(TESTFR_ACT)))


# --- controlled station (outstation) ----------------------------------------------------------------------------------------------------
@dataclass
class Point:
    ioa: int
    type_id: int                     # monitoring type used to report it
    value: float | int | bool = 0
    quality: int = 0
    deadband: float = 0.0            # spontaneous reporting threshold for analogue points
    _last_sent: float | int | bool | None = None


class Outstation:
    """Point database + request handling for one common address. Commands are executed through `on_command(ioa, value) -> bool`; set-points and single commands
    that arrive with the S/E bit set are *selected* and must be followed by an execute for the same IOA within `select_timeout_s`."""

    def __init__(self, common_addr: int, link: Link, on_command: Callable[[int, float | int | bool], bool] | None = None, select_timeout_s: float = 10.0,
                 now: Callable[[], float] = time.monotonic, *, operation_mode: OperationMode | None = None) -> None:
        self.ca, self.link, self.now = common_addr, link, now
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self.points: dict[int, Point] = {}
        self.on_command = on_command or (lambda ioa, v: True)
        self.select_timeout = select_timeout_s
        self.selected: dict[int, tuple[float | int | bool, float]] = {}
        link.on_asdu = self.handle

    def add(self, p: Point) -> None:
        self.points[p.ioa] = p

    def _reply(self, a: Asdu, cot: int, negative: bool = False) -> None:
        self.link.send_asdu(Asdu(a.type_id, cot, a.common_addr, a.objects, negative, a.test, a.originator))

    def handle(self, a: Asdu) -> None:
        if a.common_addr != self.ca and a.common_addr != 0xFFFF:
            return self.link.send_asdu(Asdu(a.type_id, COT_UNKNOWN_CA, a.common_addr, a.objects, True, a.test, a.originator))
        if a.type_id == C_IC_NA_1 and a.cot == COT_ACT:
            self._reply(a, COT_ACTCON)
            for p in sorted(self.points.values(), key=lambda p: p.ioa):
                self._report(p, COT_INTROGEN)
            return self._reply(a, COT_ACTTERM)
        if a.type_id in (C_SC_NA_1, C_DC_NA_1, C_SE_NC_1) and a.cot == COT_ACT:
            o = a.objects[0]
            try:
                self._interlock.check("iec104", "select" if o.select else "operate", f"station:{self.ca}/{o.ioa}", o.value)
            except OperationBlocked:
                return self._reply(a, COT_ACTCON, True)
            if o.ioa not in self.points:
                return self._reply(a, COT_UNKNOWN_IOA, True)
            if o.select:
                self.selected[o.ioa] = (o.value, self.now())
                return self._reply(a, COT_ACTCON)
            sel = self.selected.pop(o.ioa, None)
            if sel is None or self.now() - sel[1] > self.select_timeout or sel[0] != o.value:
                return self._reply(a, COT_ACTCON, True)               # execute without a valid, matching select: negative confirmation
            ok = bool(self.on_command(o.ioa, o.value))
            self._reply(a, COT_ACTCON, not ok)
            if ok:
                self.points[o.ioa].value = o.value
                self._reply(a, COT_ACTTERM)
            return
        if a.type_id == C_CS_NA_1 and a.cot == COT_ACT:
            return self._reply(a, COT_ACTCON)
        self.link.send_asdu(Asdu(a.type_id, COT_UNKNOWN_TYPE, a.common_addr, a.objects, True, a.test, a.originator))

    def _report(self, p: Point, cot: int) -> None:
        self.link.send_asdu(Asdu(p.type_id, cot, self.ca, [InfoObject(p.ioa, p.value, p.quality, time=time.time() if p.type_id in (M_SP_TB_1, M_ME_TF_1) else None)]))
        p._last_sent = p.value

    def update(self, ioa: int, value: float | int | bool, quality: int = 0) -> bool:
        """Set a measurement; reports spontaneously (COT 3) when it changed beyond the deadband (analogue) or at all (binary). Returns True if a report was sent."""
        p = self.points[ioa]
        p.value, p.quality = value, quality
        if p._last_sent is None or (abs(float(value) - float(p._last_sent)) > p.deadband if p.type_id in (M_ME_NA_1, M_ME_NB_1, M_ME_NC_1, M_ME_TF_1) else value != p._last_sent):
            if self.link.active:
                self._report(p, COT_SPONT)
                return True
        return False


# --- controlling station (master) ---------------------------------------------------------------------------------------------------------
class Master:
    def __init__(self, common_addr: int, link: Link) -> None:
        self.ca, self.link = common_addr, link
        self.values: dict[int, InfoObject] = {}
        self.confirmations: list[Asdu] = []
        link.on_asdu = self.handle

    def handle(self, a: Asdu) -> None:
        if a.type_id in (M_SP_NA_1, M_DP_NA_1, M_ME_NA_1, M_ME_NB_1, M_ME_NC_1, M_SP_TB_1, M_ME_TF_1):
            for o in a.objects:
                self.values[o.ioa] = o
        else:
            self.confirmations.append(a)

    def interrogate(self) -> None:
        self.link.send_asdu(Asdu(C_IC_NA_1, COT_ACT, self.ca, [InfoObject(0, qualifier=20)]))

    def command(self, type_id: int, ioa: int, value: float | int | bool, select: bool) -> None:
        self.link.send_asdu(Asdu(type_id, COT_ACT, self.ca, [InfoObject(ioa, value, select=select)]))


# --- TCP wrappers ---------------------------------------------------------------------------------------------------------------------------
class TcpStation:
    """Serves one controlled station over TCP (one connection at a time is enough for tests and gateways)."""

    def __init__(self, common_addr: int, host: str = "127.0.0.1", port: int = 0, **kw) -> None:
        self.srv = socket.socket(); self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((host, port)); self.srv.listen(2)
        self.host, self.port = self.srv.getsockname()
        self.common_addr, self.kw = common_addr, kw
        self.outstation: Outstation | None = None
        self._stop = threading.Event()
        self.ready = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            lock = threading.Lock()

            def send(b: bytes, c=c, lock=lock) -> None:
                with lock:
                    c.sendall(b)

            link = Link(send)
            self.outstation = Outstation(self.common_addr, link, **self.kw)
            self.ready.set()
            sp = FrameSplitter()
            try:
                while not self._stop.is_set():
                    d = c.recv(4096)
                    if not d:
                        break
                    for raw in sp.feed(d):
                        link.receive(raw)
            except (LinkError, OSError):
                pass
            finally:
                c.close()

    def close(self) -> None:
        self._stop.set()
        try:
            socket.create_connection((self.host, self.port), timeout=0.5).close()
        except OSError:
            pass
        self.srv.close()
