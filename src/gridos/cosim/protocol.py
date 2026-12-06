"""Wire format + reliable-delivery state machines for the 0.5 s federate exchange.

Frame (big-endian): 'GOCS' | ver u8 | type u8 (0 DATA, 1 ACK) | channel u8 | step u32 | len u32 | payload | CRC32
This is what an ns-3 application or an OMNeT++ module must speak to join the co-simulation (see docs/COSIM.md).

Guarantees (tested): every step's message is delivered exactly once and in step order despite loss, duplication,
reordering and bit corruption; corrupted frames are rejected by CRC; a step that can never be delivered is detected
as a *gap* (reported, never silent) so the federates cannot desynchronise unnoticed.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

MAGIC, VERSION = b"GOCS", 1
T_DATA, T_ACK = 0, 1
HDR = struct.Struct("!4sBBBII")


class FrameError(Exception):
    pass


@dataclass(frozen=True)
class Frame:
    ftype: int
    channel: int
    step: int
    payload: bytes = b""


def encode(f: Frame) -> bytes:
    body = HDR.pack(MAGIC, VERSION, f.ftype, f.channel, f.step, len(f.payload)) + f.payload
    return body + struct.pack("!I", zlib.crc32(body))


def decode(data: bytes) -> Frame:
    if len(data) < HDR.size + 4:
        raise FrameError("short")
    body, crc = data[:-4], struct.unpack("!I", data[-4:])[0]
    if zlib.crc32(body) != crc:
        raise FrameError("crc")
    magic, ver, ft, ch, step, ln = HDR.unpack_from(body)
    if magic != MAGIC or ver != VERSION or ln != len(body) - HDR.size:
        raise FrameError("header")
    return Frame(ft, ch, step, body[HDR.size:])


@dataclass
class RdtSender:
    channel: int = 0
    rto_s: float = 0.06
    max_tries: int = 60
    pending: dict = field(default_factory=dict)      # step -> [payload, tries, next_due]
    acked: set = field(default_factory=set)
    failed: set = field(default_factory=set)
    retransmissions: int = 0
    tries_by_step: dict = field(default_factory=dict)

    def submit(self, step: int, payload: bytes, now: float) -> None:
        self.pending[step] = [payload, 0, now]

    def due(self, now: float) -> list[bytes]:
        out = []
        for step, rec in list(self.pending.items()):
            if rec[2] <= now + 1e-12:
                if rec[1] >= self.max_tries:
                    self.failed.add(step); del self.pending[step]; continue
                if rec[1] > 0:
                    self.retransmissions += 1
                rec[1] += 1; rec[2] = now + self.rto_s
                self.tries_by_step[step] = rec[1]
                out.append(encode(Frame(T_DATA, self.channel, step, rec[0])))
        return out

    def next_due(self) -> float | None:
        return min((r[2] for r in self.pending.values()), default=None)

    def on_ack(self, step: int) -> None:
        if self.pending.pop(step, None) is not None:
            self.acked.add(step)


class ReorderBuffer:
    """Shared by the stop-and-wait and the windowed receiver: in-order release from ``buffer`` and gap declaration. Needs ``expected``, ``buffer``, ``delivered``, ``gaps``, ``_gap_since``, ``gap_timeout_s``."""

    def _drain(self, now: float) -> list:
        out = []
        while self.expected in self.buffer:
            out.append((self.expected, self.buffer.pop(self.expected), now))
            self.expected += 1
            self._gap_since = None if not self.buffer else now
        self.delivered.extend(out)
        return out

    def check_gap(self, now: float) -> list:
        """A missing step older than gap_timeout while later steps wait is declared a gap and skipped (reported)."""
        if self.buffer and self._gap_since is not None and now - self._gap_since >= self.gap_timeout_s:
            nxt = min(self.buffer)
            self.gaps.extend(range(self.expected, nxt))
            self.expected = nxt
            return self._drain(now)
        return []


@dataclass
class RdtReceiver(ReorderBuffer):
    channel: int = 0
    gap_timeout_s: float = 1.0
    expected: int = 0
    buffer: dict = field(default_factory=dict)
    delivered: list = field(default_factory=list)    # (step, payload, t)
    gaps: list = field(default_factory=list)
    duplicates: int = 0
    out_of_order: int = 0
    corrupt_rejected: int = 0
    _gap_since: float | None = None

    def on_bytes(self, data: bytes, now: float):
        """Returns (ack_bytes | None, newly_delivered list)."""
        try:
            f = decode(data)
        except FrameError:
            self.corrupt_rejected += 1
            return None, []
        if f.ftype != T_DATA or f.channel != self.channel:
            return None, []
        ack = encode(Frame(T_ACK, self.channel, f.step))
        if f.step < self.expected or f.step in self.buffer:
            self.duplicates += 1
            return ack, []
        if f.step > self.expected:
            self.out_of_order += 1
            if self._gap_since is None:
                self._gap_since = now
        self.buffer[f.step] = f.payload
        return ack, self._drain(now)

    @property
    def exactly_once_in_order(self) -> bool:
        steps = [s for s, _, _ in self.delivered]
        return steps == sorted(set(steps)) and len(steps) == len(set(steps))
