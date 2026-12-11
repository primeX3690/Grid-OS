"""Edge resilience: strictly monotonic timestamps, reconnect with exponential backoff + full jitter, and an offline-first uplink
(durable store-and-forward journal) that tells ``safe_mode`` when the cloud/control link is lost."""
from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass

from ..native_bridge import StoreForward


class MonotonicClock:
    """Wall-clock based but never goes backwards or repeats (NTP step-back, VM pause, leap smear). Safe to use as a record key."""

    def __init__(self, source=time.time, tick: float = 1e-6):
        self._src, self._tick, self._last, self._lock = source, tick, 0.0, threading.Lock()

    def now(self) -> float:
        with self._lock:
            t = self._src()
            self._last = t if t > self._last else self._last + self._tick
            return self._last


@dataclass
class ReconnectPolicy:
    base_s: float = 0.5
    cap_s: float = 60.0
    factor: float = 2.0
    rng: random.Random | None = None

    def delay(self, attempt: int) -> float:
        """Full jitter (AWS-style): uniform(0, min(cap, base * factor^attempt)) - avoids a thundering herd when a substation backhaul returns."""
        r = self.rng or random
        return r.uniform(0.0, min(self.cap_s, self.base_s * self.factor ** max(attempt, 0)))


class EdgeUplink:
    """Durable queue between the edge and the control centre. ``enqueue`` always succeeds locally (fsync optional); ``flush`` sends in order,
    acknowledges only what the sender confirmed, and backs off with jitter on failure. ``link_up`` feeds ``SafeModeSupervisor.step``."""

    def __init__(self, path: str, send, policy: ReconnectPolicy | None = None, clock: MonotonicClock | None = None, sync: bool = False,
                 offline_after_s: float = 5.0, on_state=None):
        self.j = StoreForward(path)
        self.send, self.policy, self.clock, self.sync = send, policy or ReconnectPolicy(), clock or MonotonicClock(), sync
        self.offline_after_s, self.on_state = offline_after_s, on_state
        self.attempt, self.next_try, self.last_ok, self.link_up = 0, 0.0, self.clock.now(), True

    def enqueue(self, record: dict) -> int:
        rec = dict(record)
        rec["_ts"] = self.clock.now()                    # monotonic capture time, preserved across the outage
        return self.j.append(json.dumps(rec, separators=(",", ":")).encode(), self.sync)

    @property
    def backlog(self) -> int:
        return self.j.pending

    def flush(self, batch: int = 200, now: float | None = None) -> int:
        now = self.clock.now() if now is None else now
        if now < self.next_try:
            return 0
        sent = 0
        while True:
            rows = self.j.unacked(batch)
            if not rows:
                break
            try:
                self.send([json.loads(p) for _, p in rows])
            except Exception:
                self.attempt += 1
                self.next_try = now + self.policy.delay(self.attempt)
                self._state(now)
                return sent
            self.j.ack(rows[-1][0])
            sent += len(rows)
            self.attempt, self.last_ok = 0, now
        self._state(now)
        return sent

    def _state(self, now: float) -> None:
        up = (now - self.last_ok) < self.offline_after_s
        if up != self.link_up:
            self.link_up = up
            if self.on_state:
                self.on_state(up, now)
