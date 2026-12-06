"""Layer 1/3 — IoE packet header specification (the metadata attached to every energy packet).

Fixed 64-byte binary header (big endian):

  off  len  field
    0    4  magic            b"IOE1"
    4    1  version          1
    5    1  flags            bit0 GPS_LOCKED, bit1 HOLDOVER, bit2 GREEN_ONLY, bit3 SIGNED
    6    1  qos              priority token: level (2 bits, 0 critical .. 3 deferrable) | sector code (6 bits)
    7    1  time_quality     0 = locked to GPS, 1..15 = holdover class (clock error grows), 15 = unknown
    8    8  ts_us            microseconds since the Unix epoch (GPS-disciplined when GPS_LOCKED)
   16    8  seq              per-source sequence number (replay / ordering)
   24    2  src              source node id (16 bit, from the registry)
   26    2  dst              destination node id
   28    8  quanta           energy quanta carried (see quantizer.EnergyQuantizer)
   36    4  quantum_wh       size of one quantum in watt-hours
   40    8  nonce            random, makes ids unguessable and unique even for identical fields
   48   16  packet_id        first 16 bytes of SHA3-256(bytes 0..47) — unique cryptographic string

Optional trailer: 64-byte Ed25519 signature over the 64 header bytes (flag SIGNED).

``ProtocolRegistry`` maps node names and sector names to the 16-bit / 6-bit codes.  The header carries what
Layer 3 routing needs (source, dest, priority, quantity) plus the integrity fields; ``verify`` recomputes the id
and checks the signature, so a header edited in transit or at rest is detected.
"""
from __future__ import annotations

import hashlib
import os
import struct
import time
from dataclasses import dataclass, field

from gridos.common.types import EnergyPacket, Priority
from gridos.l2_mesh.crypto import Identity, verify as ed_verify

MAGIC = b"IOE1"
VERSION = 1
FLAG_GPS, FLAG_HOLDOVER, FLAG_GREEN, FLAG_SIGNED = 1, 2, 4, 8
_FMT = ">4sBBBBQQHHQI"          # up to and including quantum_wh -> 40 bytes
_BODY_LEN = struct.calcsize(_FMT)
_HDR_LEN = _BODY_LEN + 8 + 16            # body | nonce | id = 64 bytes

SECTORS = ("residential", "commercial", "heavy_industry", "transport", "hospital", "defence", "data_center",
           "water", "telecom", "ev_flexible", "grid_service", "other")


class HeaderError(Exception):
    pass


@dataclass
class ProtocolRegistry:
    nodes: dict = field(default_factory=dict)       # name -> 16-bit id
    sectors: tuple = SECTORS

    def node_id(self, name: str) -> int:
        if name not in self.nodes:
            if len(self.nodes) >= 0xFFFF:
                raise HeaderError("node id space exhausted")
            self.nodes[name] = len(self.nodes) + 1
        return self.nodes[name]

    def node_name(self, nid: int) -> str:
        for k, v in self.nodes.items():
            if v == nid:
                return k
        raise HeaderError(f"unknown node id {nid}")

    def sector_code(self, sector: str) -> int:
        return self.sectors.index(sector) if sector in self.sectors else self.sectors.index("other")


@dataclass
class GpsClock:
    """Timestamp source.  ``locked=False`` -> holdover: the header says so instead of pretending to be GPS time."""
    locked: bool = True
    holdover_class: int = 0
    offset_us: int = 0          # simulated disciplined-clock error (tests)

    def now_us(self) -> int:
        return int(time.time() * 1e6) + self.offset_us

    def quality(self) -> int:
        return 0 if self.locked else max(1, min(15, self.holdover_class or 1))


@dataclass
class PacketHeader:
    ts_us: int
    seq: int
    src: str
    dst: str
    qos_level: int
    sector: str
    quanta: int
    quantum_wh: int
    flags: int = FLAG_GPS
    time_quality: int = 0
    nonce: bytes = field(default_factory=lambda: os.urandom(8))
    packet_id: bytes = b""
    signature: bytes = b""

    # ------------------------------------------------------------------ id and codec
    def _body(self, reg: ProtocolRegistry) -> bytes:
        qos = ((self.qos_level & 0x3) << 6) | (reg.sector_code(self.sector) & 0x3F)
        return struct.pack(_FMT, MAGIC, VERSION, self.flags, qos, self.time_quality, self.ts_us, self.seq,
                           reg.node_id(self.src), reg.node_id(self.dst), self.quanta, self.quantum_wh)

    def compute_id(self, reg: ProtocolRegistry) -> bytes:
        return hashlib.sha3_256(self._body(reg) + self.nonce).digest()[:16]

    def seal(self, reg: ProtocolRegistry, signer: Identity | None = None) -> "PacketHeader":
        if signer is not None:
            self.flags |= FLAG_SIGNED
        self.packet_id = self.compute_id(reg)
        if signer is not None:
            self.signature = signer.sign(self._body(reg) + self.packet_id)
        return self

    def pack(self, reg: ProtocolRegistry) -> bytes:
        out = self._body(reg) + self.nonce + self.packet_id
        if self.flags & FLAG_SIGNED:
            out += self.signature
        return out

    @classmethod
    def unpack(cls, data: bytes, reg: ProtocolRegistry) -> "PacketHeader":
        if len(data) < _HDR_LEN:
            raise HeaderError("short header")
        magic, ver, flags, qos, tq, ts, seq, src, dst, quanta, qwh = struct.unpack(_FMT, data[:_BODY_LEN])
        if magic != MAGIC or ver != VERSION:
            raise HeaderError("bad magic/version")
        nonce, pid = data[_BODY_LEN:_BODY_LEN + 8], data[_BODY_LEN + 8:_HDR_LEN]
        sig = data[_HDR_LEN:_HDR_LEN + 64] if flags & FLAG_SIGNED else b""
        if flags & FLAG_SIGNED and len(sig) != 64:
            raise HeaderError("truncated signature")
        sector = reg.sectors[qos & 0x3F] if (qos & 0x3F) < len(reg.sectors) else "other"
        h = cls(ts, seq, reg.node_name(src), reg.node_name(dst), qos >> 6, sector, quanta, qwh, flags, tq, nonce, pid, sig)
        return h

    def verify(self, reg: ProtocolRegistry, public: bytes | None = None) -> bool:
        """Header is intact iff the id matches the fields (needs the nonce) and, if signed, the signature verifies."""
        if self.packet_id != self.compute_id(reg):
            return False
        if self.flags & FLAG_SIGNED:
            if public is None:
                return False
            return ed_verify(public, self.signature, self._body(reg) + self.packet_id)
        return True

    # ------------------------------------------------------------------ helpers
    @property
    def energy_wh(self) -> int:
        return self.quanta * self.quantum_wh

    @property
    def priority(self) -> Priority:
        return Priority(self.qos_level)

    @property
    def id_hex(self) -> str:
        return self.packet_id.hex()


_SECTOR_FOR_PRIORITY = {Priority.CRITICAL: "hospital", Priority.ESSENTIAL: "heavy_industry",
                        Priority.NORMAL: "residential", Priority.DEFERRABLE: "ev_flexible"}


def header_for(pkt: EnergyPacket, reg: ProtocolRegistry, clock: GpsClock | None = None, seq: int = 0,
               sector: str | None = None, quantum_wh: int = 1000, signer: Identity | None = None) -> PacketHeader:
    clock = clock or GpsClock()
    flags = (FLAG_GPS if clock.locked else FLAG_HOLDOVER) | (FLAG_GREEN if pkt.green_only else 0)
    wh = pkt.quantity_mwh * 1e6
    quanta = int(round(wh / quantum_wh))
    h = PacketHeader(clock.now_us(), seq, pkt.source, pkt.dest, int(pkt.priority),
                     sector or _SECTOR_FOR_PRIORITY[pkt.priority], quanta, quantum_wh, flags, clock.quality())
    return h.seal(reg, signer)
