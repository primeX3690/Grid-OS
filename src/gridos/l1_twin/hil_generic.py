"""Generic hardware-in-the-loop (HIL) API: ONE canonical frame, pluggable vendor translators, three transports (UDP, shared memory, in-process).

Canonical frame (little-endian): ``GHIL`` | ver u8 | flags u8 | n u16 | seq u32 | t_ns u64 | n x float32 | crc32 (over everything before it).
Vendor translators turn a canonical value vector into the byte layout a real-time simulator's UDP/socket block expects and back. THE LAYOUTS BELOW ARE CONFIGURABLE
ASSUMPTIONS (byte order, word type, header, scaling): they must be set to match the send/receive block configured in the user's own model (Opal-RT eMEGASIM / Artemis
UDP/OpAsync blocks, RTDS RSCAD GTNET-SKT, Typhoon HIL Schematic Editor) and verified with a loopback test against the real device. No vendor SDK or licensed API is bundled."""
from __future__ import annotations
from gridos.config import OperationMode
from .interlock import OperationInterlock

import socket
import struct
import threading
import time
import zlib
from dataclasses import dataclass, field

MAGIC = b"GHIL"
_HDR = struct.Struct("<4sBBHIQ")


class FrameError(ValueError):
    pass


def encode_frame(seq: int, t_ns: int, values, flags: int = 0) -> bytes:
    vals = [float(v) for v in values]
    if len(vals) > 65535:
        raise FrameError("too many channels")
    body = _HDR.pack(MAGIC, 1, flags, len(vals), seq & 0xFFFFFFFF, t_ns) + struct.pack(f"<{len(vals)}f", *vals)
    return body + struct.pack("<I", zlib.crc32(body))


def decode_frame(b: bytes) -> dict:
    if len(b) < _HDR.size + 4:
        raise FrameError("short frame")
    magic, ver, flags, n, seq, t_ns = _HDR.unpack_from(b)
    if magic != MAGIC or ver != 1:
        raise FrameError("bad magic/version")
    if len(b) != _HDR.size + 4 * n + 4:
        raise FrameError("length does not match channel count")
    if struct.unpack_from("<I", b, len(b) - 4)[0] != zlib.crc32(b[:-4]):
        raise FrameError("crc mismatch")
    return {"seq": seq, "t_ns": t_ns, "flags": flags, "values": list(struct.unpack_from(f"<{n}f", b, _HDR.size))}


@dataclass
class VendorProfile:
    name: str
    byte_order: str = "<"                  # "<" little, ">" big
    word: str = "f64"                      # f32 | f64 | i32 (scaled integer)
    header: bytes = b""
    trailer: bytes = b""
    int_scale: float = 1000.0              # for word == i32: engineering value * int_scale
    channels: int = 0                      # expected channel count (0 = any)
    note: str = ""

    def to_vendor(self, values) -> bytes:
        v = [float(x) for x in values]
        if self.channels and len(v) != self.channels:
            raise FrameError(f"{self.name}: expected {self.channels} channels, got {len(v)}")
        bo = self.byte_order
        if self.word == "f32":
            body = struct.pack(f"{bo}{len(v)}f", *v)
        elif self.word == "f64":
            body = struct.pack(f"{bo}{len(v)}d", *v)
        elif self.word == "i32":
            ints = [int(round(x * self.int_scale)) for x in v]
            if any(abs(i) >= 2 ** 31 for i in ints):
                raise FrameError("value overflows a 32-bit word at this scaling")
            body = struct.pack(f"{bo}{len(v)}i", *ints)
        else:
            raise FrameError(f"unknown word type {self.word}")
        return self.header + body + self.trailer

    def from_vendor(self, b: bytes) -> list:
        h, t = len(self.header), len(self.trailer)
        if b[:h] != self.header or (t and b[len(b) - t:] != self.trailer):
            raise FrameError(f"{self.name}: header/trailer mismatch")
        body = b[h:len(b) - t if t else len(b)]
        size = {"f32": 4, "f64": 8, "i32": 4}[self.word]
        if len(body) % size or (self.channels and len(body) // size != self.channels):
            raise FrameError(f"{self.name}: payload size does not match the configured channel count")
        n = len(body) // size
        if self.word == "i32":
            return [i / self.int_scale for i in struct.unpack(f"{self.byte_order}{n}i", body)]
        return list(struct.unpack(f"{self.byte_order}{n}{'f' if self.word == 'f32' else 'd'}", body))


PROFILES = {
    "opal_rt": VendorProfile("opal_rt", "<", "f64", note="eMEGASIM/Artemis async UDP vector of doubles (assumed layout - set to your OpAsyncUDP / UDP-Send block)"),
    "rtds_gtnet_skt": VendorProfile("rtds_gtnet_skt", ">", "i32", int_scale=1000.0, note="GTNET-SKT 32-bit big-endian words, scaled integers (assumed - match the GTNET-SKT scaling in RSCAD)"),
    "typhoon_hil": VendorProfile("typhoon_hil", "<", "f32", note="little-endian float32 vector (assumed - match the model's UDP/Modbus bridge)"),
}


def load_profile(d: dict) -> VendorProfile:
    d = dict(d)
    for k in ("header", "trailer"):
        if isinstance(d.get(k), str):
            d[k] = bytes.fromhex(d[k])
    allowed = {"name", "byte_order", "word", "header", "trailer", "int_scale", "channels", "note"}
    bad = set(d) - allowed
    if bad:
        raise FrameError(f"unknown profile keys {sorted(bad)}")
    return VendorProfile(**d)


# ---------------------------------------------------------------- transports
class SharedMemoryExchange:
    """Single-slot shared-memory mailbox with a seqlock: readers never see a torn frame (they retry or get None)."""

    def __init__(self, name: str | None = None, capacity: int = 4096, create: bool = True):
        from multiprocessing import shared_memory
        self.cap = capacity
        self.shm = shared_memory.SharedMemory(name=name, create=create, size=16 + capacity) if create else shared_memory.SharedMemory(name=name)
        self.name = self.shm.name
        if create:
            self.shm.buf[:16] = b"\x00" * 16

    def write(self, frame: bytes) -> None:
        if len(frame) > self.cap:
            raise FrameError("frame larger than the mailbox")
        b = self.shm.buf
        s = struct.unpack_from("<Q", b, 0)[0]
        struct.pack_into("<Q", b, 0, s + 1)                         # odd = write in progress
        struct.pack_into("<I", b, 8, len(frame)); b[16:16 + len(frame)] = frame
        struct.pack_into("<Q", b, 0, s + 2)

    def read(self, retries: int = 100) -> bytes | None:
        b = self.shm.buf
        for _ in range(retries):
            s1 = struct.unpack_from("<Q", b, 0)[0]
            if s1 == 0:
                return None
            if s1 & 1:
                continue
            n = struct.unpack_from("<I", b, 8)[0]
            data = bytes(b[16:16 + n])
            if struct.unpack_from("<Q", b, 0)[0] == s1:
                return data
        return None

    def close(self, unlink: bool = False) -> None:
        self.shm.close()
        if unlink:
            self.shm.unlink()


class UdpLink:
    def __init__(self, local_port: int, remote: tuple, timeout: float = 0.2, *,
                 operation_mode: OperationMode | None = None):
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("0.0.0.0" if local_port else "127.0.0.1", local_port))
        self.s.settimeout(timeout)
        self.remote = remote
        self.port = self.s.getsockname()[1]

    def send(self, b: bytes) -> None:
        self._interlock.check("hil_vendor_udp", "write", str(self.remote), {"payload_bytes": len(b)})
        self.s.sendto(b, self.remote)

    def recv(self, n: int = 65535) -> bytes | None:
        try:
            return self.s.recvfrom(n)[0]
        except (socket.timeout, ConnectionResetError):
            # Windows reports ICMP port-unreachable from a disconnected HIL target as WSAECONNRESET.
            return None

    def close(self):
        self.s.close()


class GenericHil:
    """exchange(values) -> values: canonical vector out to the simulator, canonical vector back. Counts drops; never blocks longer than the link timeout."""

    def __init__(self, link: UdpLink, profile: VendorProfile, clock=time.monotonic_ns):
        self.link, self.profile, self.clock, self.seq, self.drops, self.bad = link, profile, clock, 0, 0, 0

    def exchange(self, values) -> list | None:
        self.seq += 1
        self.link.send(self.profile.to_vendor(values))
        raw = self.link.recv()
        if raw is None:
            self.drops += 1
            return None
        try:
            return self.profile.from_vendor(raw)
        except FrameError:
            self.bad += 1
            return None
