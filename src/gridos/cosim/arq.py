"""Windowed selective-repeat ARQ for sub-second (50 ms) co-simulation exchange.

The v0.7 channel (`RdtSender`) retransmits one step at a time on a fixed RTO. With a 50 ms step and a ~45 ms round trip a single
loss is repaired too late for the step deadline. Two things fix that and both are here:

1. **Windowed ARQ** — many steps in flight (send window), receiver returns a *cumulative + selective* ack (SACK: next expected step and a 64-bit
   bitmap of what it already holds beyond that), the sender retransmits on SACK evidence (fast retransmit, ``dupthresh`` later steps seen)
   rather than waiting for the timer, and the RTO is adaptive (RFC 6298 SRTT/RTTVAR, Karn's rule, per-step exponential backoff).
2. **Deadline protection** — an ARQ cannot beat the speed of light: a repair needs a round trip. For a deadline shorter than the RTT only
   *proactive* redundancy helps, so a frame can *bundle* the still-unacknowledged earlier steps (a later frame repairs an earlier loss for free) and
   each frame can be sent as k staggered copies. k adapts to the measured loss so that P(miss) ~ p^k <= ``target_miss``.

Wire (extends the GOCS frame, version 1, still CRC32-protected; old receivers ignore the new types):
  T_SACK   (2): payload = cum u32 | bitmap u64 | loss_permille u16   (bit i set -> step cum+1+i held; loss = forward-link frame loss
                seen by the receiver over its last 64 frame ids)
  T_BUNDLE (3): payload = fid u32 | n u8 | n x (step u32 | len u32 | bytes)    (fid = unique id of every transmitted frame, copies included)
"""
from __future__ import annotations

import heapq
import itertools
import math
import struct
from dataclasses import dataclass, field

from .link import SimLink
from .protocol import Frame, FrameError, ReorderBuffer, T_ACK, T_DATA, decode, encode

T_SACK, T_BUNDLE = 2, 3
_SACK = struct.Struct("!IQH")
_FID = struct.Struct("!I")
_ENT = struct.Struct("!II")
MAX_BUNDLE = 32
MAX_PAYLOAD = 60_000


def encode_sack(channel: int, cum: int, bitmap: int, loss_permille: int = 0) -> bytes:
    return encode(Frame(T_SACK, channel, cum, _SACK.pack(cum & 0xFFFFFFFF, bitmap & (2**64 - 1), min(1000, max(0, loss_permille)))))


def decode_sack(f: Frame) -> tuple[int, int, int]:
    if f.ftype != T_SACK or len(f.payload) != _SACK.size:
        raise FrameError("sack")
    return _SACK.unpack(f.payload)


def encode_bundle(channel: int, entries: list[tuple[int, bytes]], fid: int = 0) -> bytes:
    if not 1 <= len(entries) <= MAX_BUNDLE:
        raise ValueError("bundle size")
    body = _FID.pack(fid & 0xFFFFFFFF) + bytes([len(entries)]) + b"".join(_ENT.pack(s, len(p)) + p for s, p in entries)
    return encode(Frame(T_BUNDLE, channel, entries[-1][0], body))


def decode_bundle(f: Frame) -> tuple[int, list[tuple[int, bytes]]]:
    if f.ftype != T_BUNDLE or len(f.payload) < _FID.size + 1:
        raise FrameError("bundle")
    fid = _FID.unpack_from(f.payload)[0]
    n, off, out = f.payload[_FID.size], _FID.size + 1, []
    if not 1 <= n <= MAX_BUNDLE:
        raise FrameError("bundle count")
    for _ in range(n):
        if off + _ENT.size > len(f.payload):
            raise FrameError("bundle short")
        s, ln = _ENT.unpack_from(f.payload, off)
        off += _ENT.size
        if ln > MAX_PAYLOAD or off + ln > len(f.payload):
            raise FrameError("bundle len")
        out.append((s, f.payload[off:off + ln]))
        off += ln
    if off != len(f.payload):
        raise FrameError("bundle trailing")
    return fid, out


@dataclass
class _Rec:
    payload: bytes
    t_first: float
    t_last: float
    tries: int = 0
    sacked: bool = False
    rto: float = 0.1
    due: float = 0.0


@dataclass
class WindowedSender:
    channel: int = 0
    window: int = 64
    init_rto_s: float = 0.1
    min_rto_s: float = 0.03
    max_rto_s: float = 1.0
    dupthresh: int = 2
    bundle: int = 4                    # extra still-unacked earlier steps carried by each frame (0 = this frame only)
    max_copies: int = 1                # >1 enables staggered proactive copies
    copy_gap_s: float = 0.004
    target_miss: float = 0.02          # adaptive copies aim for p_loss^k <= target_miss
    adaptive: bool = True
    max_tries: int = 40
    # state
    srtt: float | None = None
    rttvar: float = 0.0
    p_hat: float = 0.0
    pending: dict = field(default_factory=dict)
    queue: list = field(default_factory=list)
    acked_below: int = 0
    failed: set = field(default_factory=set)
    retransmissions: int = 0
    fast_retransmissions: int = 0
    frames_sent: int = 0
    bytes_sent: int = 0
    tries_by_step: dict = field(default_factory=dict)
    _extra: list = field(default_factory=list)        # (time, step) staggered copies
    _fid: int = 0

    # --- timing ---
    def rto(self) -> float:
        if self.srtt is None:
            return self.init_rto_s
        return min(self.max_rto_s, max(self.min_rto_s, self.srtt + 4 * self.rttvar))

    def _sample(self, rtt: float) -> None:
        if self.srtt is None:
            self.srtt, self.rttvar = rtt, rtt / 2
        else:
            self.rttvar = 0.75 * self.rttvar + 0.25 * abs(self.srtt - rtt)
            self.srtt = 0.875 * self.srtt + 0.125 * rtt

    def copies(self) -> int:
        if self.max_copies <= 1:
            return 1
        if not self.adaptive:
            return self.max_copies
        if self.p_hat < 0.01:
            return 1                                 # link looks clean: no redundancy tax
        p = min(max(self.p_hat, 0.02), 0.9)
        return max(1, min(self.max_copies, math.ceil(math.log(self.target_miss) / math.log(p))))

    # --- API ---
    def submit(self, step: int, payload: bytes, now: float) -> None:
        if len(payload) > MAX_PAYLOAD:
            raise ValueError("payload too large")
        if len(self.pending) < self.window:
            self.pending[step] = _Rec(payload, now, now, 0, False, self.rto(), now)
        else:
            self.queue.append((step, payload, now))

    def _admit(self, now: float) -> None:
        while self.queue and len(self.pending) < self.window:
            s, p, t = self.queue.pop(0)
            self.pending[s] = _Rec(p, t, now, 0, False, self.rto(), now)

    def _frame_for(self, step: int) -> bytes:
        rec = self.pending[step]
        older = [s for s in sorted(self.pending) if s < step and not self.pending[s].sacked][-self.bundle:] if self.bundle > 0 else []
        self._fid += 1
        return encode_bundle(self.channel, [(s, self.pending[s].payload) for s in older] + [(step, rec.payload)], self._fid)

    def _emit(self, step: int, now: float, out: list, fast: bool = False) -> None:
        rec = self.pending[step]
        if rec.tries >= self.max_tries:
            self.failed.add(step)
            del self.pending[step]
            return
        if rec.tries > 0:
            self.retransmissions += 1
            self.fast_retransmissions += int(fast)
            rec.rto = min(self.max_rto_s, rec.rto * 2) if not fast else rec.rto
        rec.tries += 1
        rec.t_last = now
        rec.due = now + rec.rto
        self.tries_by_step[step] = rec.tries
        fr = self._frame_for(step)
        out.append(fr)
        self.frames_sent += 1
        self.bytes_sent += len(fr)
        if rec.tries == 1:
            for i in range(1, self.copies()):
                self._extra.append((now + i * self.copy_gap_s, step))

    def due(self, now: float) -> list[bytes]:
        self._admit(now)
        out: list = []
        for s in sorted(self.pending):
            rec = self.pending.get(s)
            if rec is not None and rec.due <= now + 1e-12 and not rec.sacked:
                self._emit(s, now, out)
            elif rec is not None and rec.sacked and rec.due <= now + 1e-12:
                rec.due = now + rec.rto          # held by the receiver, keep waiting for the cumulative ack
        still = []
        for t, s in self._extra:
            if t <= now + 1e-12:
                rec = self.pending.get(s)
                if rec is not None and not rec.sacked:
                    fr = self._frame_for(s)
                    out.append(fr)
                    self.frames_sent += 1
                    self.bytes_sent += len(fr)
            else:
                still.append((t, s))
        self._extra = still
        return out

    def next_due(self) -> float | None:
        c = [r.due for r in self.pending.values() if not r.sacked] + [t for t, _ in self._extra]
        return min(c) if c else None

    def on_ack_bytes(self, data: bytes, now: float) -> list[bytes]:
        """Handle a SACK frame; returns frames to send immediately (fast retransmits)."""
        try:
            f = decode(data)
            if f.channel != self.channel:
                return []
            if f.ftype == T_ACK:                      # legacy per-step ack
                self._acked(f.step, now)
                return []
            cum, bitmap, loss_pm = decode_sack(f)
        except (FrameError, struct.error):
            return []
        self.p_hat = 0.8 * self.p_hat + 0.2 * (loss_pm / 1000.0)
        for s in [s for s in self.pending if s < cum]:
            self._acked(s, now)
        self.acked_below = max(self.acked_below, cum)
        for i in range(64):
            if bitmap >> i & 1:
                s = cum + 1 + i
                if s in self.pending and not self.pending[s].sacked:
                    rec = self.pending[s]
                    rec.sacked = True
                    if rec.tries == 1:
                        self._sample(now - rec.t_last)
        out: list = []
        held = sorted(s for s, r in self.pending.items() if r.sacked)
        for s in sorted(self.pending):
            rec = self.pending[s]
            if rec.sacked:
                continue
            later = sum(1 for h in held if h > s)
            guard = (0.5 if rec.tries == 1 else 1.0) * (self.srtt or 0.0)
            if later >= self.dupthresh and now - rec.t_last >= guard:
                self._emit(s, now, out, fast=True)
        self._admit(now)
        return out

    def _acked(self, step: int, now: float) -> None:
        rec = self.pending.pop(step, None)
        if rec is None:
            return
        if not rec.sacked:
            if rec.tries == 1:
                self._sample(now - rec.t_last)


@dataclass
class WindowedReceiver(ReorderBuffer):
    channel: int = 0
    gap_timeout_s: float = 0.25
    expected: int = 0
    buffer: dict = field(default_factory=dict)
    delivered: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    duplicates: int = 0
    out_of_order: int = 0
    corrupt_rejected: int = 0
    _gap_since: float | None = None
    _fids: set = field(default_factory=set)
    _fid_max: int = -1

    def loss_permille(self) -> int:
        if self._fid_max < 15:
            return 0
        lo = self._fid_max - 63
        got = sum(1 for x in self._fids if x >= lo)
        span = min(64, self._fid_max + 1)
        return int(round(1000 * max(0.0, 1.0 - got / span)))

    def on_bytes(self, data: bytes, now: float):
        try:
            f = decode(data)
            if f.channel != self.channel:
                return None, []
            if f.ftype == T_DATA:
                items = [(f.step, f.payload)]
            elif f.ftype == T_BUNDLE:
                fid, items = decode_bundle(f)
                self._fids.add(fid)
                self._fid_max = max(self._fid_max, fid)
                if len(self._fids) > 256:
                    self._fids = {x for x in self._fids if x >= self._fid_max - 63}
            else:
                return None, []
        except (FrameError, struct.error):
            self.corrupt_rejected += 1
            return None, []
        new_any = False
        for step, payload in items:
            if step < self.expected or step in self.buffer:
                self.duplicates += 1
                continue
            if step > self.expected:
                self.out_of_order += 1
                if self._gap_since is None:
                    self._gap_since = now
            self.buffer[step] = payload
            new_any = True
        delivered = self._drain(now)
        return self.sack(), delivered

    def sack(self) -> bytes:
        bm = 0
        for s in self.buffer:
            i = s - self.expected - 1
            if 0 <= i < 64:
                bm |= 1 << i
        return encode_sack(self.channel, self.expected, bm, self.loss_permille())

    @property
    def exactly_once_in_order(self) -> bool:
        steps = [s for s, _, _ in self.delivered]
        return steps == sorted(set(steps)) and len(steps) == len(set(steps))


@dataclass
class Delivery:
    delivered: bool
    t_delivered: float | None
    tries: int


class WindowedChannel:
    """Virtual-time sender + receiver + two impaired links (same role as `ReliableChannel`, windowed/SACK)."""

    def __init__(self, fwd: SimLink, back: SimLink | None = None, channel: int = 0, gap_timeout_s: float = 0.5, **sender_kw):
        self.fwd, self.back = fwd, back or SimLink(seed=fwd.seed + 101)
        self.tx, self.rx = WindowedSender(channel=channel, **sender_kw), WindowedReceiver(channel, gap_timeout_s)
        self.heap: list = []
        self._n = itertools.count()
        self.t = 0.0
        self.t_deliv: dict = {}
        self.back_frames = 0

    def _push(self, t, kind, data):
        heapq.heappush(self.heap, (t, next(self._n), kind, data))

    def _tx_frames(self, now, frames):
        for fr in frames:
            for t, d in self.fwd.transmit(now, fr):
                self._push(t, "data", d)

    def _handle(self, t, kind, data):
        if kind == "data":
            ack, delivered = self.rx.on_bytes(data, t)
            for step, _, tt in delivered:
                self.t_deliv.setdefault(step, tt)
            if ack:
                self.back_frames += 1
                for ta, d in self.back.transmit(t, ack):
                    self._push(ta, "ack", d)
        else:
            self._tx_frames(t, self.tx.on_ack_bytes(data, t))

    def advance(self, t_end: float) -> None:
        """Process every event up to t_end."""
        guard = 0
        while guard < 10_000_000:
            guard += 1
            cands = []
            if self.heap:
                cands.append(self.heap[0][0])
            nd = self.tx.next_due()
            if nd is not None:
                cands.append(max(nd, self.t))
            if self.rx.buffer and self.rx._gap_since is not None:
                cands.append(self.rx._gap_since + self.rx.gap_timeout_s)
            if not cands:
                break
            t = min(cands)
            if t > t_end + 1e-12:
                break
            self.t = max(self.t, t)
            while self.heap and self.heap[0][0] <= self.t + 1e-12:
                tt, _, kind, data = heapq.heappop(self.heap)
                self._handle(tt, kind, data)
            self._tx_frames(self.t, self.tx.due(self.t))
            for g in self.rx.check_gap(self.t):
                self.t_deliv.setdefault(g[0], g[2])
        self.t = max(self.t, t_end)

    def send(self, step: int, payload: bytes, now: float, **_) -> Delivery:
        self.advance(now)
        self.tx.submit(step, payload, now)
        self._tx_frames(now, self.tx.due(now))
        td = self.t_deliv.get(step)
        return Delivery(td is not None, td, self.tx.tries_by_step.get(step, 0))

    def flush(self, now: float, horizon_s: float = 10.0) -> None:
        t = max(now, self.t)
        end = t + horizon_s
        while t <= end and (self.tx.pending or self.tx.queue or self.heap or self.rx.buffer):
            t += 0.01
            self.advance(t)

    def delivery(self, step: int) -> Delivery:
        td = self.t_deliv.get(step)
        return Delivery(td is not None, td, self.tx.tries_by_step.get(step, 0))

    @property
    def stats(self) -> dict:
        return {"delivered": len(self.rx.delivered), "retransmissions": self.tx.retransmissions,
                "fast_retransmissions": self.tx.fast_retransmissions, "duplicates_dropped": self.rx.duplicates,
                "out_of_order": self.rx.out_of_order, "corrupt_rejected": self.rx.corrupt_rejected, "gaps": list(self.rx.gaps),
                "failed": sorted(self.tx.failed), "exactly_once_in_order": self.rx.exactly_once_in_order,
                "frames_sent": self.tx.frames_sent, "sack_frames": self.back_frames, "srtt_ms": None if self.tx.srtt is None else round(self.tx.srtt * 1e3, 1),
                "p_loss_estimate": round(self.tx.p_hat, 3)}
