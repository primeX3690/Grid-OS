"""Data-path transports (design note block 1: "MQTT or gRPC-like ultra-fast protocols").

* ``Broker`` — MQTT semantics in process: topic filters with ``+`` and ``#``, retained messages, QoS 0/1 (QoS 1 = redelivered until
  acknowledged, at-least-once). Real brokers/clients stay behind ``l1_twin.telemetry`` (paho, optional extra).
* ``StreamServer`` / ``StreamClient`` — gRPC-style client-streaming over a real TCP socket: length-prefixed binary frames, a monotonic
  stream sequence, cumulative acks, client-side resend after reconnect (no loss, no duplicate delivery to the handler). This is NOT gRPC
  (grpcio/protobuf/HTTP2 are not installed here); it has the properties the note asks for and a measurable latency, and can sit behind a
  gRPC service one-to-one (one message type: ``Batch``).
Frame:  magic 0x47 0x53 | u32 length | u64 seq | payload (struct-packed samples: u16 name_len, name, f64 ts, f64 value) ... | u32 crc32 of header+payload.
"""
from __future__ import annotations

import socket
import socketserver
import struct
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Callable

MAGIC = b"GS"


# ----------------------------------------------------------------------------- MQTT-style broker
def topic_matches(filt: str, topic: str) -> bool:
    f, t = filt.split("/"), topic.split("/")
    for i, seg in enumerate(f):
        if seg == "#":
            return i == len(f) - 1
        if i >= len(t):
            return False
        if seg != "+" and seg != t[i]:
            return False
    return len(f) == len(t)


@dataclass
class _Sub:
    filt: str
    cb: Callable[[str, bytes], None]
    qos: int
    pending: dict = field(default_factory=dict)       # msg id -> (topic, payload)


class Broker:
    def __init__(self) -> None:
        self.subs: list[_Sub] = []
        self.retained: dict[str, bytes] = {}
        self._id = 0
        self.delivered = 0

    def subscribe(self, filt: str, cb: Callable[[str, bytes], None], qos: int = 0) -> _Sub:
        s = _Sub(filt, cb, qos); self.subs.append(s)
        for t, p in self.retained.items():
            if topic_matches(filt, t):
                cb(t, p)
        return s

    def publish(self, topic: str, payload: bytes, qos: int = 0, retain: bool = False) -> int:
        if retain:
            if payload:
                self.retained[topic] = payload
            else:
                self.retained.pop(topic, None)
        n = 0
        for s in self.subs:
            if topic_matches(s.filt, topic):
                if min(qos, s.qos) >= 1:
                    self._id += 1; s.pending[self._id] = (topic, payload)
                    self._deliver(s, self._id)
                else:
                    s.cb(topic, payload)
                n += 1; self.delivered += 1
        return n

    def _deliver(self, s: _Sub, mid: int) -> None:
        t, p = s.pending[mid]
        try:
            s.cb(t, p)
            s.pending.pop(mid, None)               # callback returned = acknowledged
        except Exception:
            pass                                    # stays pending until redelivery

    def redeliver(self) -> int:
        n = 0
        for s in self.subs:
            for mid in list(s.pending):
                self._deliver(s, mid); n += 1
        return n


# ----------------------------------------------------------------------------- stream frames
def encode_batch(samples: list[tuple[str, float, float]]) -> bytes:
    b = bytearray(struct.pack(">I", len(samples)))
    for name, ts, v in samples:
        nb = name.encode(); b += struct.pack(">H", len(nb)) + nb + struct.pack(">dd", ts, v)
    return bytes(b)


def decode_batch(buf: bytes) -> list[tuple[str, float, float]]:
    (n,) = struct.unpack_from(">I", buf, 0); o = 4; out = []
    if n > len(buf):
        raise ValueError("bad count")
    for _ in range(n):
        (L,) = struct.unpack_from(">H", buf, o); o += 2
        name = buf[o:o + L].decode(); o += L
        ts, v = struct.unpack_from(">dd", buf, o); o += 16
        out.append((name, ts, v))
    if o != len(buf):
        raise ValueError("trailing bytes")
    return out


def frame(seq: int, payload: bytes) -> bytes:
    head = MAGIC + struct.pack(">IQ", len(payload), seq)
    return head + payload + struct.pack(">I", zlib.crc32(head + payload) & 0xFFFFFFFF)


def _recvn(sock: socket.socket, n: int) -> bytes | None:
    b = bytearray()
    while len(b) < n:
        c = sock.recv(n - len(b))
        if not c:
            return None
        b += c
    return bytes(b)


def read_frame(sock: socket.socket):
    h = _recvn(sock, 14)
    if h is None:
        return None
    if h[:2] != MAGIC:
        raise ValueError("bad magic")
    ln, seq = struct.unpack(">IQ", h[2:])
    if ln > 16 * 1024 * 1024:
        raise ValueError("frame too large")
    body = _recvn(sock, ln + 4)
    if body is None:
        return None
    if zlib.crc32(h + body[:-4]) & 0xFFFFFFFF != struct.unpack(">I", body[-4:])[0]:
        raise ValueError("crc")
    return seq, body[:-4]


class StreamServer:
    """Accepts batches; calls ``handler(samples)`` exactly once per sequence number; replies with a cumulative ack (8 bytes)."""

    def __init__(self, handler: Callable[[list], None], host: str = "127.0.0.1", port: int = 0):
        self.handler, self.next_seq, self.dup_dropped, self.bad_frames = handler, 1, 0, 0
        outer = self

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                while True:
                    try:
                        r = read_frame(self.request)
                    except Exception:
                        outer.bad_frames += 1
                        return
                    if r is None:
                        return
                    seq, payload = r
                    if seq == outer.next_seq:
                        try:
                            outer.handler(decode_batch(payload))
                        except Exception:
                            outer.bad_frames += 1
                            return
                        outer.next_seq += 1
                    elif seq < outer.next_seq:
                        outer.dup_dropped += 1          # a resend of something already delivered
                    else:
                        outer.bad_frames += 1           # gap: refuse, the client resends from the ack
                        self.request.sendall(struct.pack(">Q", outer.next_seq - 1))
                        continue
                    self.request.sendall(struct.pack(">Q", outer.next_seq - 1))

        class S(socketserver.ThreadingTCPServer):
            daemon_threads = True; allow_reuse_address = True
        self.srv = S((host, port), H)
        self.addr = self.srv.server_address
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True); self.thread.start()

    def close(self) -> None:
        self.srv.shutdown(); self.srv.server_close()


class StreamClient:
    def __init__(self, addr, timeout: float = 2.0):
        self.addr, self.timeout = addr, timeout
        self.sock: socket.socket | None = None
        self.seq = 0
        self.unacked: dict[int, bytes] = {}
        self.latencies: list[float] = []
        self.resent = 0

    def _connect(self) -> None:
        self.sock = socket.create_connection(self.addr, timeout=self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _ack(self) -> int:
        b = _recvn(self.sock, 8)
        if b is None:
            raise ConnectionError("closed")
        a = struct.unpack(">Q", b)[0]
        for s in [s for s in self.unacked if s <= a]:
            del self.unacked[s]
        return a

    def send(self, samples: list, retries: int = 3) -> float:
        self.seq += 1
        fr = frame(self.seq, encode_batch(samples)); self.unacked[self.seq] = fr
        t0 = time.perf_counter()
        for attempt in range(retries + 1):
            try:
                if self.sock is None:
                    self._connect()
                    for s in sorted(self.unacked):                  # resend everything not acknowledged, in order
                        if s != self.seq:
                            self.sock.sendall(self.unacked[s]); self.resent += 1; self._ack()
                self.sock.sendall(fr)
                a = self._ack()
                if a >= self.seq:
                    dt = time.perf_counter() - t0; self.latencies.append(dt); return dt
            except (OSError, ConnectionError):
                self.close()
        raise ConnectionError("send failed after retries")

    def close(self) -> None:
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None
