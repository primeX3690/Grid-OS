"""Impaired links and reliable channels: deterministic virtual-time (tests/sims) and real UDP sockets."""
from __future__ import annotations

import heapq
import itertools
import random
import socket
import threading
import time
from dataclasses import dataclass, field

from .protocol import RdtReceiver, RdtSender, T_ACK, decode


@dataclass
class SimLink:
    """One-way link in virtual time: loss, duplication, reordering, jitter, bit corruption, outages."""
    loss: float = 0.0
    dup: float = 0.0
    reorder: float = 0.0
    corrupt: float = 0.0
    base_delay: float = 0.02
    jitter: float = 0.005
    seed: int = 0
    outages: list = field(default_factory=list)      # [(t0, t1)] total blackout windows

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def transmit(self, now: float, data: bytes) -> list[tuple[float, bytes]]:
        if any(a <= now < b for a, b in self.outages) or self.rng.random() < self.loss:
            return []
        out = []
        for _ in range(2 if self.rng.random() < self.dup else 1):
            d = self.base_delay + self.rng.random() * self.jitter
            if self.rng.random() < self.reorder:
                d += 3 * self.base_delay
            b = bytearray(data)
            if self.rng.random() < self.corrupt:
                b[self.rng.randrange(len(b))] ^= 1 << self.rng.randrange(8)
            out.append((now + d, bytes(b)))
        return out


@dataclass
class Delivery:
    delivered: bool
    t_delivered: float | None
    tries: int
    t_acked: float | None


class ReliableChannel:
    """Sender + receiver + two impaired links, event-driven in virtual time. Persistent state across messages, so late
    duplicates / reordered frames from earlier steps genuinely interleave with later ones."""

    def __init__(self, fwd: SimLink, back: SimLink | None = None, channel: int = 0, rto_s: float = 0.06,
                 max_tries: int = 60, gap_timeout_s: float = 1.0):
        self.fwd, self.back = fwd, back or SimLink(seed=fwd.seed + 101)
        self.tx, self.rx = RdtSender(channel, rto_s, max_tries), RdtReceiver(channel, gap_timeout_s)
        self.heap: list = []
        self._n = itertools.count()
        self.t = 0.0
        self.t_acked: dict = {}
        self.t_deliv: dict = {}

    def _push(self, t, kind, data):
        heapq.heappush(self.heap, (t, next(self._n), kind, data))

    def _transmit_due(self, now):
        for fr in self.tx.due(now):
            for t, d in self.fwd.transmit(now, fr):
                self._push(t, "data", d)

    def _handle(self, t, kind, data):
        if kind == "data":
            ack, delivered = self.rx.on_bytes(data, t)
            for step, _, tt in delivered:
                self.t_deliv.setdefault(step, tt)
            if ack:
                for ta, d in self.back.transmit(t, ack):
                    self._push(ta, "ack", d)
        else:
            try:
                f = decode(data)
            except Exception:
                return
            if f.ftype == T_ACK:
                self.t_acked.setdefault(f.step, t)
                self.tx.on_ack(f.step)

    def send(self, step: int, payload: bytes, now: float, horizon_s: float = 5.0, wait_ack: bool = True) -> Delivery:
        """wait_ack=False (pipelined): return as soon as the step is *delivered*; its ack and any retransmissions of earlier steps are
        processed while later steps are being sent. Needed for sub-second exchange steps — waiting for every ack serialises the steps."""
        now = max(now, self.t)
        while self.heap and self.heap[0][0] <= now + 1e-12:           # acks/data that already arrived by `now` (earlier pipelined steps)
            tt, _, kind, data = heapq.heappop(self.heap)
            self._handle(tt, kind, data)
        self.tx.submit(step, payload, now)
        t = now
        while t <= now + horizon_s:
            self._transmit_due(t)
            for g in self.rx.check_gap(t):
                self.t_deliv.setdefault(g[0], g[2])
            if step in self.t_deliv and (step in self.t_acked or not wait_ack):
                break
            if step in self.tx.failed:
                break
            cands = [self.heap[0][0]] if self.heap else []
            nd = self.tx.next_due()
            if nd is not None:
                cands.append(nd)
            if self.rx.buffer:
                cands.append(t + 0.05)
            if not cands:
                break
            t = max(t, min(cands))
            while self.heap and self.heap[0][0] <= t + 1e-12:
                tt, _, kind, data = heapq.heappop(self.heap)
                self._handle(tt, kind, data)
        self.t = t
        td = self.t_deliv.get(step)
        return Delivery(td is not None, td, self.tx.tries_by_step.get(step, 0), self.t_acked.get(step))

    def flush(self, now: float, horizon_s: float = 10.0) -> None:
        """Run the event loop until nothing is pending (acks, retransmissions, gap timeouts)."""
        t = max(now, self.t)
        while t <= now + horizon_s and (self.tx.pending or self.heap or self.rx.buffer):
            while self.heap and self.heap[0][0] <= t + 1e-12:
                tt, _, kind, data = heapq.heappop(self.heap)
                self._handle(tt, kind, data)
            self._transmit_due(t)
            for g in self.rx.check_gap(t):
                self.t_deliv.setdefault(g[0], g[2])
            cands = [self.heap[0][0]] if self.heap else []
            nd = self.tx.next_due()
            if nd is not None:
                cands.append(nd)
            if self.rx.buffer:
                cands.append(t + 0.05)
            if not cands:
                break
            t = max(t, min(cands))
            while self.heap and self.heap[0][0] <= t + 1e-12:
                tt, _, kind, data = heapq.heappop(self.heap)
                self._handle(tt, kind, data)
        self.t = t

    @property
    def stats(self) -> dict:
        return {"delivered": len(self.rx.delivered), "retransmissions": self.tx.retransmissions,
                "duplicates_dropped": self.rx.duplicates, "out_of_order": self.rx.out_of_order,
                "corrupt_rejected": self.rx.corrupt_rejected, "gaps": list(self.rx.gaps),
                "failed": sorted(self.tx.failed), "exactly_once_in_order": self.rx.exactly_once_in_order}


class UdpImpairProxy(threading.Thread):
    """Real-socket impairment: forwards datagrams between two endpoints with loss/dup/delay (a stand-in for the
    network simulator in the middle; ns-3/OMNeT++ can take its place by speaking the same frames)."""

    def __init__(self, a_addr, b_addr, loss=0.2, dup=0.1, delay=0.004, seed=1):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0)); self.sock.settimeout(0.05)
        self.port = self.sock.getsockname()[1]
        self.a, self.b, self.loss, self.dup, self.delay = a_addr, b_addr, loss, dup, delay
        self.rng = random.Random(seed); self._halt = threading.Event()
        self.forwarded = self.dropped = 0

    def run(self):
        while not self._halt.is_set():
            try:
                data, src = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            dst = self.b if src[1] == self.a[1] else self.a
            if self.rng.random() < self.loss:
                self.dropped += 1; continue
            copies = 2 if self.rng.random() < self.dup else 1
            for _ in range(copies):
                threading.Timer(self.delay * (1 + self.rng.random()), self.sock.sendto, (data, dst)).start()
                self.forwarded += 1

    def stop(self):
        self._halt.set(); self.join(timeout=1); self.sock.close()


class UdpEndpoint:
    """One side of a reliable, ordered, exactly-once step exchange over a real UDP socket (both directions)."""

    def __init__(self, peer_port: int, send_channel: int, recv_channel: int, rto_s: float = 0.03):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0)); self.sock.settimeout(0.01)
        self.port = self.sock.getsockname()[1]
        self.peer = ("127.0.0.1", peer_port)
        self.tx, self.rx = RdtSender(send_channel, rto_s, 400), RdtReceiver(recv_channel, gap_timeout_s=5.0)
        self.inbox: list = []

    def send(self, step: int, payload: bytes) -> None:
        self.tx.submit(step, payload, time.monotonic())

    def pump(self) -> None:
        now = time.monotonic()
        for fr in self.tx.due(now):
            self.sock.sendto(fr, self.peer)
        try:
            data = self.sock.recv(65535)
        except socket.timeout:
            return
        try:
            f = decode(data)
        except Exception:
            self.rx.corrupt_rejected += 1
            return
        if f.ftype == T_ACK and f.channel == self.tx.channel:
            self.tx.on_ack(f.step)
        else:
            ack, delivered = self.rx.on_bytes(data, now)
            if ack:
                self.sock.sendto(ack, self.peer)
            self.inbox.extend(delivered)

    def close(self):
        self.sock.close()
