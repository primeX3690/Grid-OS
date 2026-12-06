"""Layer 2 — sliding-window replay protection (IPsec/DTLS style) for per-issuer sequence numbers."""
from __future__ import annotations


class ReplayWindow:
    """Accepts each sequence number once. Numbers may arrive out of order inside the window; numbers older than
    `highest - size + 1` are 'stale' (cannot be proven fresh); a number seen before is a 'replay'."""

    def __init__(self, size: int = 1024):
        if size < 1:
            raise ValueError("window must be >= 1")
        self.size, self.highest, self.bitmap = size, 0, 0

    def check(self, seq: int) -> str:
        if seq <= 0:
            return "invalid"
        if seq > self.highest:
            return "ok"
        d = self.highest - seq
        if d >= self.size:
            return "stale"
        return "replay" if (self.bitmap >> d) & 1 else "ok"

    def accept(self, seq: int) -> None:
        if seq > self.highest:
            shift = seq - self.highest
            self.bitmap = ((self.bitmap << shift) | 1) & ((1 << self.size) - 1)
            self.highest = seq
        else:
            self.bitmap |= 1 << (self.highest - seq)
