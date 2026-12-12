"""DNP3 (IEEE 1815) subset: link layer with block CRCs, transport segmentation, and an outstation/master for the objects that a
substation controller needs: binary inputs (g1v2), analog inputs (g30v1 / g30v5), class polls (g60), control relay output blocks
(g12v1) with SELECT/OPERATE/DIRECT OPERATE.

Written from the standard's frame layouts and checked here with the CRC-16/DNP catalogue vector, round trips, malformed-input tests and a
real TCP loopback; NOT conformance-tested against a third-party stack (no opendnp3 here) and WITHOUT Secure Authentication (SAv5) or unsolicited
responses: say so in any claim. See docs/DOMAINS.md.
"""
from __future__ import annotations
from gridos.config import OperationMode
from gridos.l1_twin.interlock import OperationBlocked, OperationInterlock

import socketserver
import struct
import threading
from dataclasses import dataclass

START = b"\x05\x64"
FC_READ, FC_WRITE, FC_SELECT, FC_OPERATE, FC_DIRECT, FC_DIRECT_NR, FC_RESPONSE = 1, 2, 3, 4, 5, 6, 129

# CROB status codes
ST_SUCCESS, ST_TIMEOUT, ST_NO_SELECT, ST_FORMAT, ST_NOT_SUPPORTED, ST_ALREADY, ST_HW_ERROR, ST_LOCAL, ST_TOO_MANY, ST_NOT_AUTH = range(10)

_T = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0xA6BC if _c & 1 else _c >> 1       # reflected 0x3D65
    _T.append(_c)


def crc16(data: bytes) -> int:
    c = 0
    for b in data:
        c = (c >> 8) ^ _T[(c ^ b) & 0xFF]
    return (~c) & 0xFFFF


class DnpError(ValueError):
    pass


# ----------------------------------------------------------------------------- link layer
def link_frame(ctrl: int, dest: int, src: int, user: bytes) -> bytes:
    if len(user) > 250:
        raise DnpError("link user data > 250")
    head = START + bytes([len(user) + 5, ctrl]) + struct.pack("<HH", dest, src)
    out = bytearray(head + struct.pack("<H", crc16(head)))
    for i in range(0, len(user), 16):
        blk = user[i:i + 16]
        out += blk + struct.pack("<H", crc16(blk))
    return bytes(out)


def parse_link(buf: bytes):
    """-> (ctrl, dest, src, user, consumed) or None if incomplete; raises DnpError on a bad start/CRC."""
    if len(buf) < 10:
        return None
    if buf[:2] != START:
        raise DnpError("bad start")
    if crc16(buf[:8]) != struct.unpack("<H", buf[8:10])[0]:
        raise DnpError("header crc")
    ln, ctrl = buf[2], buf[3]
    if ln < 5:
        raise DnpError("length")
    dest, src = struct.unpack("<HH", buf[4:8])
    n = ln - 5
    blocks = (n + 15) // 16
    total = 10 + n + 2 * blocks
    if len(buf) < total:
        return None
    user = bytearray(); o = 10; left = n
    while left > 0:
        k = min(16, left)
        blk = buf[o:o + k]
        if crc16(blk) != struct.unpack("<H", buf[o + k:o + k + 2])[0]:
            raise DnpError("data crc")
        user += blk; o += k + 2; left -= k
    return ctrl, dest, src, bytes(user), total


def ctrl_master() -> int:
    return 0xC4          # DIR=1 PRM=1 unconfirmed user data


def ctrl_outstation() -> int:
    return 0x44


# ----------------------------------------------------------------------------- transport layer (segments of <= 249 bytes)
def segment(app: bytes, seq0: int = 0) -> list[bytes]:
    segs = []; n = max((len(app) + 248) // 249, 1)
    for i in range(n):
        hdr = ((0x40 if i == 0 else 0) | (0x80 if i == n - 1 else 0) | ((seq0 + i) & 0x3F))
        segs.append(bytes([hdr]) + app[i * 249:(i + 1) * 249])
    return segs


class Reassembler:
    def __init__(self) -> None:
        self.buf = bytearray(); self.expect = None

    def push(self, seg: bytes) -> bytes | None:
        if not seg:
            raise DnpError("empty segment")
        h = seg[0]; fir, fin, seq = bool(h & 0x40), bool(h & 0x80), h & 0x3F
        if fir:
            self.buf = bytearray(); self.expect = seq
        elif self.expect is None or seq != (self.expect + 1) & 0x3F:
            self.expect = None; self.buf = bytearray()
            raise DnpError("transport sequence")
        else:
            self.expect = seq
        self.buf += seg[1:]
        if len(self.buf) > 4096:
            self.buf = bytearray(); raise DnpError("fragment too large")
        if fin:
            out = bytes(self.buf); self.buf = bytearray(); self.expect = None
            return out
        return None


# ----------------------------------------------------------------------------- application layer
@dataclass
class Crob:
    index: int
    code: int                 # op type 3 latch-on, 4 latch-off (+0x40 close / 0x80 trip qualifiers)
    count: int = 1
    on_ms: int = 0
    off_ms: int = 0
    status: int = 0

    def pack(self) -> bytes:
        return bytes([self.code & 0xFF, self.count & 0xFF]) + struct.pack("<IIB", self.on_ms, self.off_ms, self.status)


def build_read_class(seq: int, classes=(0,)) -> bytes:
    objs = b"".join(bytes([60, 1 + c, 0x06]) for c in classes)
    return bytes([0xC0 | (seq & 0x0F), FC_READ]) + objs


def build_crob_request(seq: int, fc: int, crobs: list[Crob]) -> bytes:
    body = bytes([12, 1, 0x17, len(crobs)]) + b"".join(bytes([c.index]) + c.pack() for c in crobs)
    return bytes([0xC0 | (seq & 0x0F), fc]) + body


class Outstation:
    """Point database + request handler. ``on_operate(index, code, count) -> status`` is the actuator hook (breaker/feeder)."""

    def __init__(self, address: int = 10, binaries: int = 0, analogs: int = 0, on_operate=None, select_timeout_s: float = 10.0, now=None, *,
                 operation_mode: OperationMode | None = None):
        import time as _t
        self.address = address
        self.bi = [False] * binaries; self.ai = [0.0] * analogs
        self.on_operate = on_operate or (lambda idx, code, count: ST_SUCCESS)
        self._interlock = OperationInterlock.for_deployment(operation_mode) if on_operate is not None else None
        self.select_timeout = select_timeout_s; self._now = now or _t.monotonic
        self.selected: dict[int, tuple[Crob, float]] = {}
        self.last_seq = None; self.restart = True
        self.operations: list[tuple[int, int]] = []

    def iin(self, bad_func=False, bad_obj=False, bad_param=False) -> bytes:
        b1 = 0x80 if self.restart else 0
        b2 = (0x01 if bad_func else 0) | (0x02 if bad_obj else 0) | (0x04 if bad_param else 0)
        return bytes([b1, b2])

    def _static(self) -> bytes:
        out = b""
        if self.bi:
            out += bytes([1, 2, 0x00, 0, len(self.bi) - 1]) + bytes([0x01 | (0x80 if v else 0) for v in self.bi])
        if self.ai:
            out += bytes([30, 1, 0x00, 0, len(self.ai) - 1]) + b"".join(struct.pack("<Bi", 0x01, int(round(v))) for v in self.ai)
        return out

    def handle_app(self, app: bytes) -> bytes:
        if len(app) < 2:
            raise DnpError("short app")
        ac, fc = app[0], app[1]
        seq = ac & 0x0F
        resp_ac = 0xC0 | seq
        if fc == FC_READ:
            o = 2; ok = True; out = b""
            while o < len(app):
                if o + 3 > len(app):
                    return bytes([resp_ac, FC_RESPONSE]) + self.iin(bad_param=True)
                g, v, q = app[o], app[o + 1], app[o + 2]; o += 3
                if g == 60 and v in (1, 2, 3, 4) and q == 0x06:
                    if v == 1:
                        out += self._static()
                elif g == 1 and q == 0x06:
                    out += self._static()[:5 + len(self.bi)] if self.bi else b""
                else:
                    return bytes([resp_ac, FC_RESPONSE]) + self.iin(bad_obj=True)
            iin = self.iin(); self.restart = False          # the restart bit is reported once, until a class read has been served
            return bytes([resp_ac, FC_RESPONSE]) + iin + out
        if fc in (FC_SELECT, FC_OPERATE, FC_DIRECT, FC_DIRECT_NR):
            if len(app) < 6 or app[2:4] != bytes([12, 1]) or app[4] != 0x17:
                return bytes([resp_ac, FC_RESPONSE]) + self.iin(bad_obj=True)
            n = app[5]; o = 6; crobs = []
            for _ in range(n):
                if o + 12 > len(app):
                    return bytes([resp_ac, FC_RESPONSE]) + self.iin(bad_param=True)
                idx = app[o]; code, count, on, off, st = struct.unpack("<BBIIB", app[o + 1:o + 12]); o += 12
                crobs.append(Crob(idx, code, count, on, off, st))
            if o != len(app):
                return bytes([resp_ac, FC_RESPONSE]) + self.iin(bad_param=True)
            now = self._now(); res = []
            for c in crobs:
                if self._interlock is not None:
                    try:
                        self._interlock.check("dnp3", "select" if fc == FC_SELECT else "operate",
                                              f"station:{self.address}/{c.index}", c.code)
                    except OperationBlocked:
                        c.status = ST_NOT_AUTH
                        res.append(c)
                        continue
                if c.index >= len(self.bi):
                    c.status = ST_NOT_SUPPORTED
                elif (c.code & 0x0F) not in (3, 4):
                    c.status = ST_NOT_SUPPORTED
                elif c.count != 1:
                    c.status = ST_FORMAT
                elif fc == FC_SELECT:
                    self.selected[c.index] = (Crob(c.index, c.code, c.count, c.on_ms, c.off_ms), now); c.status = ST_SUCCESS
                else:
                    if fc == FC_OPERATE:
                        sel = self.selected.pop(c.index, None)
                        if sel is None or sel[0].code != c.code:
                            c.status = ST_NO_SELECT; res.append(c); continue
                        if now - sel[1] > self.select_timeout:
                            c.status = ST_TIMEOUT; res.append(c); continue
                    st = self.on_operate(c.index, c.code, c.count)
                    if st == ST_SUCCESS:
                        self.bi[c.index] = (c.code & 0x0F) == 3; self.operations.append((c.index, c.code))
                    c.status = st
                res.append(c)
            if fc == FC_DIRECT_NR:
                return b""
            body = bytes([12, 1, 0x17, len(res)]) + b"".join(bytes([c.index]) + c.pack() for c in res)
            return bytes([resp_ac, FC_RESPONSE]) + self.iin() + body
        return bytes([resp_ac, FC_RESPONSE]) + self.iin(bad_func=True)

    def handle_bytes(self, data: bytes, rasm: Reassembler | None = None) -> list[bytes]:
        """Process complete link frames in ``data``; returns link frames to send back."""
        rasm = rasm or Reassembler(); out = []; o = 0
        while o < len(data):
            r = parse_link(data[o:])
            if r is None:
                break
            ctrl, dest, src, user, used = r; o += used
            if dest != self.address or not user:
                continue
            app = rasm.push(user)
            if app is None:
                continue
            resp = self.handle_app(app)
            if resp:
                for i, seg in enumerate(segment(resp, 0)):
                    out.append(link_frame(ctrl_outstation(), src, self.address, seg))
        return out


def parse_response(app: bytes) -> dict:
    if len(app) < 4 or app[1] != FC_RESPONSE:
        raise DnpError("not a response")
    d = {"iin": app[2:4], "binary": [], "analog": [], "crob": []}
    o = 4
    while o < len(app):
        g, v, q = app[o], app[o + 1], app[o + 2]; o += 3
        if g == 1 and v == 2 and q == 0x00:
            a, b = app[o], app[o + 1]; o += 2
            for _ in range(b - a + 1):
                d["binary"].append(bool(app[o] & 0x80)); o += 1
        elif g == 30 and v == 1 and q == 0x00:
            a, b = app[o], app[o + 1]; o += 2
            for _ in range(b - a + 1):
                d["analog"].append(struct.unpack("<i", app[o + 1:o + 5])[0]); o += 5
        elif g == 12 and v == 1 and q == 0x17:
            n = app[o]; o += 1
            for _ in range(n):
                idx = app[o]; code, count, on, off, st = struct.unpack("<BBIIB", app[o + 1:o + 12]); o += 12
                d["crob"].append(Crob(idx, code, count, on, off, st))
        else:
            raise DnpError(f"unknown object g{g}v{v} q{q:02x}")
    return d


class Master:
    def __init__(self, address: int = 1, outstation: int = 10):
        self.addr, self.out, self.seq = address, outstation, 0

    def request(self, app: bytes) -> list[bytes]:
        return [link_frame(ctrl_master(), self.out, self.addr, seg) for seg in segment(app, 0)]

    def read_class0(self) -> list[bytes]:
        self.seq = (self.seq + 1) & 0x0F
        return self.request(build_read_class(self.seq))

    def operate(self, fc: int, crobs: list[Crob]) -> list[bytes]:
        self.seq = (self.seq + 1) & 0x0F
        return self.request(build_crob_request(self.seq, fc, crobs))

    def decode(self, frames: list[bytes]) -> dict:
        rasm = Reassembler(); app = None
        for f in frames:
            ctrl, dest, src, user, _ = parse_link(f)
            app = rasm.push(user) or app
        if app is None:
            raise DnpError("incomplete response")
        return parse_response(app)


# ----------------------------------------------------------------------------- TCP server (outstation) for loopback tests
class TcpOutstation:
    def __init__(self, out: Outstation, host: str = "127.0.0.1", port: int = 0):
        outer = out

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                buf = b""; rasm = Reassembler()
                self.request.settimeout(2.0)
                while True:
                    try:
                        d = self.request.recv(4096)
                    except OSError:
                        return
                    if not d:
                        return
                    buf += d
                    while True:
                        try:
                            r = parse_link(buf)
                        except DnpError:
                            buf = b""; break
                        if r is None:
                            break
                        used = r[4]
                        for f in outer.handle_bytes(buf[:used], rasm):
                            self.request.sendall(f)
                        buf = buf[used:]

        class S(socketserver.ThreadingTCPServer):
            daemon_threads = True; allow_reuse_address = True
        self.srv = S((host, port), H); self.addr = self.srv.server_address
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.srv.shutdown(); self.srv.server_close()
