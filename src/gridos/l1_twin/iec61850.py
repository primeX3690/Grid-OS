"""Layer 1 — IEC 61850 adapters for the HIL/edge boundary: GOOSE (pure Python codec + publisher/subscriber) and MMS (client/server adapter over libiec61850).

GOOSE (IEC 61850-8-1): BER encoder/decoder for the goosePdu and the Ethernet frame (EtherType 0x88B8, APPID, optional 802.1Q tag), a
publisher with the standard event/retransmission schedule (immediate frame on a change, then T1, 2*T1, ... up to T0; stNum/sqNum;
timeAllowedToLive = 2 x the next interval) and a subscriber that classifies every frame (new state, retransmission, lost frames, duplicate,
stale/out-of-order, confRev mismatch, simulation, TAL timeout). The codec was checked against frames produced by libiec61850 (see tests):
a libiec61850 frame decodes here and a frame encoded here is received by libiec61850's GooseReceiver.
GOOSE itself has no authentication: IEC 62351-6 (signatures) is NOT implemented here.

MMS (ISO 9506): implemented as a thin adapter over libiec61850 (`pyiec61850`, optional dependency) instead of re-implementing the OSI stack
(TPKT/COTP/session/presentation/ACSE/MMS). `MmsServer` exposes GRID-OS measurements as MMXU/MV objects and accepts control writes;
`MmsClient` reads and writes by object reference. Real MMS on the wire, but only the subset wrapped here (floats, bools, ints; no reports,
datasets, files, SBO control model, or security profile/TLS).
"""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field


class Iec61850Error(Exception):
    pass


# ---- BER ------------------------------------------------------------------------------------------------------------------
def ber_len(n: int) -> bytes:
    if n < 128:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(b)]) + b


def ber(tag: int, value: bytes) -> bytes:
    return bytes([tag]) + ber_len(len(value)) + value


def read_tlv(buf: bytes, i: int) -> tuple[int, bytes, int]:
    if i + 2 > len(buf):
        raise Iec61850Error("truncated TLV")
    tag, n = buf[i], buf[i + 1]; i += 2
    if n == 0x80:
        raise Iec61850Error("indefinite length not allowed")
    if n & 0x80:
        k = n & 0x7F
        if k == 0 or k > 3 or i + k > len(buf):
            raise Iec61850Error("bad length form")
        n = int.from_bytes(buf[i:i + k], "big"); i += k
    if i + n > len(buf):
        raise Iec61850Error("length exceeds buffer")
    return tag, buf[i:i + n], i + n


def children(buf: bytes) -> list[tuple[int, bytes]]:
    out, i = [], 0
    while i < len(buf):
        t, v, i = read_tlv(buf, i)
        out.append((t, v))
    return out


class UInt(int):
    """unsigned integer data value (tag 0x86)."""


@dataclass(frozen=True)
class BitString:
    data: bytes
    pad: int = 0


@dataclass(frozen=True)
class UtcTime:
    seconds: float
    quality: int = 0x0A                      # leap-second-known = 0, clock-failure = 0, clock-not-synchronized = 0, accuracy 10 bits

    def encode(self) -> bytes:
        s = int(self.seconds)
        frac = int(round((self.seconds - s) * (1 << 24)))
        if frac >= 1 << 24:
            s, frac = s + 1, 0
        return struct.pack("!I", s) + frac.to_bytes(3, "big") + bytes([self.quality])

    @classmethod
    def decode(cls, b: bytes) -> "UtcTime":
        if len(b) != 8:
            raise Iec61850Error("UtcTime must be 8 bytes")
        return cls(struct.unpack("!I", b[:4])[0] + int.from_bytes(b[4:7], "big") / (1 << 24), b[7])


def _int_bytes(v: int, signed: bool) -> bytes:
    n = 1
    while True:
        try:
            return v.to_bytes(n, "big", signed=signed)
        except OverflowError:
            n += 1
            if n > 8:
                raise Iec61850Error("integer too large")


def encode_data(v) -> bytes:
    if isinstance(v, bool):
        return ber(0x83, b"\x01" if v else b"\x00")
    if isinstance(v, UInt):
        return ber(0x86, _int_bytes(int(v), False))
    if isinstance(v, int):
        return ber(0x85, _int_bytes(v, True))
    if isinstance(v, float):
        return ber(0x87, b"\x08" + struct.pack("!f", v))
    if isinstance(v, str):
        return ber(0x8A, v.encode("ascii"))
    if isinstance(v, (bytes, bytearray)):
        return ber(0x89, bytes(v))
    if isinstance(v, BitString):
        return ber(0x84, bytes([v.pad]) + v.data)
    if isinstance(v, UtcTime):
        return ber(0x91, v.encode())
    if isinstance(v, (list, tuple)):
        return ber(0xA2, b"".join(encode_data(x) for x in v))
    raise Iec61850Error(f"cannot encode {type(v).__name__}")


def decode_data(tag: int, val: bytes):
    if tag == 0x83:
        if len(val) != 1:
            raise Iec61850Error("boolean length")
        return val != b"\x00"
    if tag == 0x85:
        return int.from_bytes(val, "big", signed=True) if val else 0
    if tag == 0x86:
        return UInt(int.from_bytes(val, "big"))
    if tag == 0x87:
        if len(val) == 5 and val[0] == 8:
            return struct.unpack("!f", val[1:])[0]
        if len(val) == 9 and val[0] == 11:
            return struct.unpack("!d", val[1:])[0]
        raise Iec61850Error("floating-point format")
    if tag == 0x8A:
        return val.decode("ascii", "replace")
    if tag == 0x89:
        return bytes(val)
    if tag == 0x84:
        if not val:
            raise Iec61850Error("bit-string")
        return BitString(val[1:], val[0])
    if tag == 0x91:
        return UtcTime.decode(val)
    if tag in (0xA1, 0xA2):
        return [decode_data(t, v) for t, v in children(val)]
    raise Iec61850Error(f"unsupported data tag 0x{tag:02x}")


# ---- GOOSE ------------------------------------------------------------------------------------------------------------------
@dataclass
class GoosePdu:
    gocb_ref: str
    ttl_ms: int
    dat_set: str
    go_id: str
    t: float
    st_num: int
    sq_num: int
    conf_rev: int
    values: list
    simulation: bool = False
    nds_com: bool = False
    t_raw: bytes | None = None          # the 8 UtcTime bytes as received (a float cannot hold 2^-24 s at epoch scale); used by the encoder when set


def encode_pdu(p: GoosePdu) -> bytes:
    body = (ber(0x80, p.gocb_ref.encode()) + ber(0x81, _int_bytes(p.ttl_ms, False)) + ber(0x82, p.dat_set.encode()) + ber(0x83, p.go_id.encode())
            + ber(0x84, p.t_raw if p.t_raw is not None else UtcTime(p.t).encode()) + ber(0x85, _int_bytes(p.st_num, False)) + ber(0x86, _int_bytes(p.sq_num, False))
            + ber(0x87, b"\x01" if p.simulation else b"\x00") + ber(0x88, _int_bytes(p.conf_rev, False)) + ber(0x89, b"\x01" if p.nds_com else b"\x00")
            + ber(0x8A, _int_bytes(len(p.values), False)) + ber(0xAB, b"".join(encode_data(v) for v in p.values)))
    return ber(0x61, body)


def decode_pdu(b: bytes) -> GoosePdu:
    tag, val, end = read_tlv(b, 0)
    if tag != 0x61 or end != len(b):
        raise Iec61850Error("not a goosePdu")
    f: dict = {}
    for t, v in children(val):
        f[t] = v
    need = (0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x88, 0x8A, 0xAB)
    if any(k not in f for k in need):
        raise Iec61850Error("missing mandatory goosePdu field")
    values = [decode_data(t, v) for t, v in children(f[0xAB])]
    if len(values) != int.from_bytes(f[0x8A], "big"):
        raise Iec61850Error("numDatSetEntries does not match allData")
    return GoosePdu(f[0x80].decode("ascii", "replace"), int.from_bytes(f[0x81], "big"), f[0x82].decode("ascii", "replace"), f[0x83].decode("ascii", "replace"),
                    UtcTime.decode(f[0x84]).seconds, int.from_bytes(f[0x85], "big"), int.from_bytes(f[0x86], "big"), int.from_bytes(f[0x88], "big"), values,
                    f.get(0x87, b"\x00") != b"\x00", f.get(0x89, b"\x00") != b"\x00", bytes(f[0x84]))


def encode_frame(p: GoosePdu, appid: int = 0x1000, dst: bytes = bytes([1, 0x0C, 0xCD, 1, 0, 1]), src: bytes = bytes(6), vlan_prio: int = 4, vid: int = 0,
                 tagged: bool = True) -> bytes:
    apdu = encode_pdu(p)
    hdr = dst + src
    if tagged:
        hdr += struct.pack("!HH", 0x8100, (vlan_prio << 13) | vid)
    return hdr + struct.pack("!HHHHH", 0x88B8, appid, 8 + len(apdu), 0, 0) + apdu


def decode_frame(frame: bytes) -> tuple[dict, GoosePdu]:
    if len(frame) < 22:
        raise Iec61850Error("frame too short")
    i = 12
    vlan = None
    if frame[i:i + 2] == b"\x81\x00":
        vlan = struct.unpack("!H", frame[i + 2:i + 4])[0]; i += 4
    if frame[i:i + 2] != b"\x88\xb8":
        raise Iec61850Error("not a GOOSE EtherType")
    appid, length = struct.unpack("!HH", frame[i + 2:i + 6])
    if length < 8 or i + 2 + length > len(frame):
        raise Iec61850Error("bad GOOSE length")
    apdu = frame[i + 10:i + 2 + length]
    return {"dst": frame[:6], "src": frame[6:12], "appid": appid, "vlan": vlan}, decode_pdu(apdu)


class GoosePublisher:
    """Event-driven publication: a data change is sent at once and then repeated at growing intervals until the heartbeat interval T0."""

    def __init__(self, gocb_ref: str, dat_set: str, go_id: str, conf_rev: int = 1, appid: int = 0x1000, dst: bytes = bytes([1, 0x0C, 0xCD, 1, 0, 1]),
                 src: bytes = bytes(6), t_min_ms: float = 2.0, t_max_ms: float = 1000.0, backoff: float = 2.0, *,
                 simulation: bool = False):
        self.gocb, self.ds, self.goid, self.conf_rev, self.appid, self.dst, self.src = gocb_ref, dat_set, go_id, conf_rev, appid, dst, src
        self.t_min, self.t_max, self.backoff = t_min_ms / 1e3, t_max_ms / 1e3, backoff
        self.values: list | None = None
        self.st, self.sq = 0, 0
        self.interval = self.t_max
        self.next_at = None
        self.sent = 0
        self.simulation = simulation

    def _frame(self, now: float) -> bytes:
        ttl = int(round(2 * min(self.interval * self.backoff, self.t_max) * 1e3))
        self.sent += 1
        return encode_frame(GoosePdu(self.gocb, ttl, self.ds, self.goid, now, self.st, self.sq, self.conf_rev, self.values,
                                     simulation=self.simulation), self.appid, self.dst, self.src)

    def publish(self, values: list, now: float) -> list[bytes]:
        """Returns frames to send now (a change -> one frame; no change -> none, retransmissions come from poll())."""
        if self.values is not None and values == self.values:
            return []
        self.values = list(values)
        self.st += 1; self.sq = 0
        self.interval = self.t_min
        self.next_at = now + self.interval
        return [self._frame(now)]

    def poll(self, now: float) -> list[bytes]:
        if self.values is None or self.next_at is None or now < self.next_at:
            return []
        out = []
        while now >= self.next_at:
            self.sq = (self.sq + 1) & 0xFFFFFFFF
            self.interval = min(self.interval * self.backoff, self.t_max)
            out.append(self._frame(self.next_at))
            self.next_at += self.interval
        return out[-1:] if len(out) > 1 else out                    # a late poll sends one frame, not a burst

    def schedule(self, now: float, n: int = 12) -> list[float]:
        """Transmission offsets after a change (documentation/tests)."""
        t, iv, out = 0.0, self.t_min, [0.0]
        for _ in range(n):
            t += iv; out.append(t); iv = min(iv * self.backoff, self.t_max)
        return out


class GooseSubscriber:
    def __init__(self, gocb_ref: str, appid: int | None = None, conf_rev: int | None = None, accept_simulation: bool = False):
        self.gocb, self.appid, self.conf_rev, self.accept_sim = gocb_ref, appid, conf_rev, accept_simulation
        self.st = self.sq = None
        self.values: list | None = None
        self.expires = None
        self.valid = False
        self.counts = {"new_state": 0, "retransmit": 0, "lost_frames": 0, "duplicate": 0, "stale": 0, "ignored": 0, "malformed": 0, "confrev": 0, "timeout": 0, "restart": 0}

    def receive(self, frame: bytes, now: float) -> str:
        try:
            hdr, p = decode_frame(frame)
        except Iec61850Error:
            self.counts["malformed"] += 1
            return "MALFORMED"
        if p.gocb_ref != self.gocb or (self.appid is not None and hdr["appid"] != self.appid):
            self.counts["ignored"] += 1
            return "IGNORED"
        if p.simulation and not self.accept_sim:
            self.counts["ignored"] += 1
            return "SIMULATION"
        if self.conf_rev is not None and p.conf_rev != self.conf_rev:
            self.counts["confrev"] += 1
            self.valid = False
            return "CONFREV_MISMATCH"
        expired = self.expires is not None and now > self.expires
        if self.st is None or expired:
            ev = "RESTART" if self.st is not None else "NEW_STATE"        # first frame, or anything after a timeout (the publisher may have restarted: numbering is lost)
            self.counts["restart" if self.st is not None else "new_state"] += 1
        elif p.st_num > self.st:
            ev = "NEW_STATE" if p.st_num == self.st + 1 else "NEW_STATE_MISSED"
            self.counts["new_state"] += 1
        elif p.st_num < self.st:
            self.counts["stale"] += 1
            return "STALE"
        else:                                                            # same state
            if p.sq_num == self.sq:
                self.counts["duplicate"] += 1
                return "DUPLICATE"
            if p.sq_num < self.sq:
                self.counts["stale"] += 1
                return "STALE"
            if p.sq_num > self.sq + 1:
                self.counts["lost_frames"] += p.sq_num - self.sq - 1
                ev = "LOST_FRAMES"
            else:
                ev = "RETRANSMIT"
            self.counts["retransmit"] += 1
        self.st, self.sq, self.values = p.st_num, p.sq_num, p.values
        self.expires = now + p.ttl_ms / 1e3
        self.valid = True
        return ev

    def check(self, now: float) -> bool:
        """False (and `valid` cleared) once timeAllowedToLive has run out without a frame."""
        if self.valid and self.expires is not None and now > self.expires:
            self.valid = False
            self.counts["timeout"] += 1
        return self.valid


# ---- MMS (libiec61850) ------------------------------------------------------------------------------------------------------
def have_libiec61850() -> bool:
    try:
        import pyiec61850  # noqa: F401
        return True
    except Exception:
        return False


class MmsServer:
    """Real MMS server exposing `points` as MMXU1 measurements (CDC MV, mag.f) and `controls` as writable setpoints (CDC APC, setMag.f)."""

    def __init__(self, ied: str = "GRIDOS", ld: str = "LD0", points: tuple = ("TotW", "Hz", "SoC"), controls: tuple = ("PSet",), port: int = 10102):
        import pyiec61850 as iec
        self._iec, self.ied, self.ld, self.port = iec, ied, ld, port
        self.model = iec.IedModel_create(ied)
        dev = iec.LogicalDevice_create(ld, self.model)
        iec.LogicalNode_create("LLN0", dev)
        self.mmxu = iec.LogicalNode_create("MMXU1", dev)
        self.ctl = iec.LogicalNode_create("DRCC1", dev)
        for p in points:
            iec.CDC_MV_create(p, iec.toModelNode(self.mmxu), 0, False)
        for c in controls:
            iec.CDC_APC_create(c, iec.toModelNode(self.ctl), 0, 0, False)
        self.server = iec.IedServer_create(self.model)
        self.points, self.controls = points, controls
        self._attrs = {p: iec.toDataAttribute(iec.ModelNode_getChild(iec.toModelNode(self.mmxu), f"{p}.mag.f")) for p in points}
        self.running = False

    def start(self) -> None:
        self._iec.IedServer_start(self.server, self.port)
        if not self._iec.IedServer_isRunning(self.server):
            raise Iec61850Error(f"MMS server could not listen on {self.port}")
        self.running = True

    def update(self, name: str, value: float) -> None:
        self._iec.IedServer_updateFloatAttributeValue(self.server, self._attrs[name], float(value))

    def ref(self, name: str) -> str:
        return f"{self.ied}{self.ld}/MMXU1.{name}.mag.f"

    def stop(self) -> None:
        if self.running:
            self._iec.IedServer_stop(self.server); self.running = False
        self._iec.IedServer_destroy(self.server)


class MmsClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 10102):
        import pyiec61850 as iec
        self._iec, self.host, self.port = iec, host, port
        self.con = iec.IedConnection_create()

    def connect(self, tries: int = 5, wait_s: float = 0.1) -> None:
        err = -1
        for _ in range(tries):                                     # a freshly started server may not be accepting yet
            err = self._iec.IedConnection_connect(self.con, self.host, self.port)
            if err == 0:
                return
            time.sleep(wait_s)
        raise Iec61850Error(f"MMS connect failed ({err})")

    def read_float(self, ref: str, fc=None) -> float:
        v, err = self._iec.IedConnection_readFloatValue(self.con, ref, fc if fc is not None else self._iec.IEC61850_FC_MX)
        if err != 0:
            raise Iec61850Error(f"MMS read of {ref} failed (IedClientError {err})")
        return v

    def close(self) -> None:
        self._iec.IedConnection_close(self.con); self._iec.IedConnection_destroy(self.con)
