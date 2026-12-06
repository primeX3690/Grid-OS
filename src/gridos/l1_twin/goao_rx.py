"""Layer 1 — executable specification of the GOAO receiver (the gateway side of `hil_driver.UdpBackend`).

The frame is `GOAO | version | sequence u32 | bits | 16 x int16 | CRC32` (see `hil_driver.frame_format()`). A receiver on the real-time target has to: validate length, CRC, magic/version and the
resolution; track the sequence number (wrap-safe: duplicates and out-of-order frames are dropped, skipped numbers are counted as gaps); convert DAC codes to volts exactly as
`hil_channelmap.DacDriver` does; and, when no valid frame arrives within `watchdog_s`, go to a safe state (hold the last volts, or drive 0 V) until frames resume.
This class is that behaviour in Python (tests, loopback, a gateway on a Linux host); `tools/goao/goao_rx.h` is the same state machine in C99 for a model's C block, and
tests/test_goao_rx.py replays the same frame/timestamp sequence through both and compares every output. No vendor model (RT-LAB / RSCAD) exists in this repository and nothing was run on a
DAC card: the vendor-specific part is only "write `volts` to the 16 analog outputs".
"""
from __future__ import annotations

import socket
import time
from dataclasses import dataclass, field

from .hil_driver import _HDR, unpack_frame

OK, BAD_LEN, BAD_CRC, BAD_HDR, BAD_BITS, DUP, OLD = range(7)
WAITING, LIVE, SAFE = range(3)


@dataclass
class GoaoReceiver:
    bits: int = 16
    v_range: float = 10.0
    policy: str = "hold"                       # hold | zero
    watchdog_s: float = 0.5
    volts: list = field(default_factory=lambda: [0.0] * 16)
    codes: list = field(default_factory=lambda: [0] * 16)
    state: int = WAITING
    last_seq: int | None = None
    last_rx_s: float = 0.0
    frames_ok: int = 0
    bad_len: int = 0
    bad_crc: int = 0
    bad_hdr: int = 0
    bad_bits: int = 0
    dup: int = 0
    old: int = 0
    gaps: int = 0
    timeouts: int = 0

    def __post_init__(self):
        if self.bits not in (12, 16) or self.policy not in ("hold", "zero"):
            raise ValueError("bits must be 12 or 16, policy hold or zero")

    def feed(self, data: bytes, now_s: float) -> int:
        """One received UDP payload -> result code (OK, BAD_LEN, BAD_CRC, BAD_HDR, BAD_BITS, DUP, OLD). Outputs change only on OK."""
        if len(data) != _HDR.size + 32 + 4:
            self.bad_len += 1
            return BAD_LEN
        try:
            seq, bits, codes = unpack_frame(data)
        except ValueError as e:
            msg = str(e)
            if "CRC" in msg:
                self.bad_crc += 1
                return BAD_CRC
            self.bad_hdr += 1
            return BAD_HDR
        if bits != self.bits:
            self.bad_bits += 1
            return BAD_BITS
        if self.last_seq is not None:
            d = (seq - self.last_seq) & 0xFFFFFFFF
            d = d - (1 << 32) if d >= (1 << 31) else d
            if d == 0:
                self.dup += 1
                return DUP
            if d < 0:
                self.old += 1
                return OLD
            if d > 1:
                self.gaps += d - 1
        half1 = float((1 << (self.bits - 1)) - 1)
        self.codes = list(codes)
        self.volts = [max(-self.v_range, min(self.v_range, c / half1 * self.v_range)) for c in codes]
        self.last_seq, self.last_rx_s, self.state = seq, now_s, LIVE
        self.frames_ok += 1
        return OK

    def tick(self, now_s: float) -> int:
        """Watchdog: LIVE -> SAFE when nothing valid arrived within watchdog_s. Returns the state."""
        if self.state == LIVE and self.watchdog_s > 0 and now_s - self.last_rx_s > self.watchdog_s:
            self.state = SAFE
            self.timeouts += 1
            if self.policy == "zero":
                self.volts, self.codes = [0.0] * 16, [0] * 16
        return self.state

    def counters(self) -> tuple:
        return (self.frames_ok, self.bad_len, self.bad_crc, self.bad_hdr, self.bad_bits, self.dup, self.old, self.gaps, self.timeouts)


def serve(port: int, rx: GoaoReceiver, on_frame=None, host: str = "0.0.0.0", stop=None, poll_s: float = 0.01) -> None:
    """Blocking UDP gateway for a Linux host: feed every datagram to `rx`, call `on_frame(rx)` after each accepted frame, tick the watchdog. `stop` is a threading.Event."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((host, port))
    s.settimeout(poll_s)
    try:
        while stop is None or not stop.is_set():
            try:
                data, _ = s.recvfrom(2048)
                if rx.feed(data, time.monotonic()) == OK and on_frame:
                    on_frame(rx)
            except socket.timeout:
                pass
            rx.tick(time.monotonic())
    finally:
        s.close()
