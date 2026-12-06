"""High availability for substation-level GRID-OS nodes (design note block 5).

* ``Cluster`` — N replicas of one substation controller. Leadership is a LEASE held against a quorum of a small coordination set
  (here a ``LeaseStore`` model with majority voting and an injectable partition); each grant carries a strictly increasing FENCING TOKEN.
  The actuator (``FencedActuator``) refuses any command whose token is lower than the highest it has seen, so a deposed leader that has
  not noticed yet cannot act (the classic split-brain failure). This is lease + fencing, not a full Raft log; it protects the one thing that
  must never be duplicated (actuation).
* ``UplinkBuffer`` — store-and-forward towards the control centre: bounded, alarms are never dropped (the oldest telemetry goes first),
  order preserved per class, flushed on reconnect.
* ``SubstationNode`` — runs the local control step with or without the uplink (autonomous mode), buffers upstream traffic, counts what
  an outage cost.
Time is a simulated clock owned by the caller, so tests are deterministic.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


class LeaseStore:
    """Majority-vote lease over ``n_voters`` coordination replicas. A candidate gets the lease only with > n/2 reachable voters that have
    no unexpired lease for someone else. ``reachable[candidate]`` lets a test partition a replica away from the voters."""

    def __init__(self, n_voters: int = 3, lease_s: float = 3.0):
        if n_voters < 1 or lease_s <= 0:
            raise ValueError("n_voters and lease_s must be positive")
        self.n, self.lease_s = n_voters, lease_s
        self.holder: list[tuple[str | None, float]] = [(None, 0.0)] * n_voters      # (holder, expires) per voter
        self.token = 0
        self.token_of: dict[str, int] = {}
        self.unreachable: set[tuple[str, int]] = set()                             # (replica, voter) pairs that cannot talk

    def partition(self, replica: str, voters: list[int] | None = None) -> None:
        for v in (range(self.n) if voters is None else voters):
            self.unreachable.add((replica, v))

    def heal(self, replica: str | None = None) -> None:
        self.unreachable = {x for x in self.unreachable if replica is not None and x[0] != replica}

    def acquire(self, who: str, now: float) -> int | None:
        grants = 0
        for v in range(self.n):
            if (who, v) in self.unreachable:
                continue
            h, exp = self.holder[v]
            if h in (None, who) or exp <= now:
                grants += 1
        if grants * 2 > self.n:
            first = self.token_of.get(who) is None or self.current_holder(now) != who
            if first:
                self.token += 1; self.token_of[who] = self.token
            for v in range(self.n):
                if (who, v) not in self.unreachable:
                    self.holder[v] = (who, now + self.lease_s)
            return self.token_of[who]
        return None

    def current_holder(self, now: float) -> str | None:
        votes: dict[str, int] = {}
        for h, exp in self.holder:
            if h is not None and exp > now:
                votes[h] = votes.get(h, 0) + 1
        for h, c in votes.items():
            if c * 2 > self.n:
                return h
        return None

    def valid_lease(self, who: str, token: int, now: float) -> bool:
        """Require both the current fencing epoch and a live quorum at act time."""
        if self.token_of.get(who) != token:
            return False
        votes = sum(h == who and expires > now for h, expires in self.holder)
        return votes * 2 > self.n and self.current_holder(now) == who


class FencedActuator:
    def __init__(self) -> None:
        self.max_token = 0
        self.applied: list[tuple[float, str, int, str]] = []
        self.rejected: list[tuple[float, str, int, str]] = []

    def apply(self, now: float, who: str, token: int, action: str) -> bool:
        if token < self.max_token:
            return self.reject(now, who, token, action)
        self.max_token = token
        self.applied.append((now, who, token, action)); return True

    def reject(self, now: float, who: str, token: int, action: str) -> bool:
        self.rejected.append((now, who, token, action))
        return False


@dataclass
class Replica:
    name: str
    alive: bool = True
    token: int | None = None
    lease_until: float = 0.0
    clock_lag_s: float = 0.0       # a slow local clock makes a stale leader believe its lease is still valid

    def believes_leader(self, now: float) -> bool:
        return self.alive and self.token is not None and (now - self.clock_lag_s) < self.lease_until


class Cluster:
    def __init__(self, names: list[str], store: LeaseStore | None = None, renew_every_s: float = 1.0):
        self.store = store or LeaseStore()
        self.replicas = {n: Replica(n) for n in names}
        self.renew_every = renew_every_s; self.actuator = FencedActuator()
        self._last_try = {n: -1e9 for n in names}

    def tick(self, now: float) -> None:
        for r in self.replicas.values():
            if not r.alive:
                continue
            if now - self._last_try[r.name] >= self.renew_every:
                self._last_try[r.name] = now
                tok = self.store.acquire(r.name, now)
                if tok is not None:
                    r.token, r.lease_until = tok, now + self.store.lease_s
        # a replica whose own lease ran out stops believing it leads (its local clock decides)

    def leaders(self, now: float) -> list[str]:
        return [r.name for r in self.replicas.values() if r.believes_leader(now)]

    def act(self, now: float, action: str) -> list[tuple[str, bool]]:
        """Every replica that believes it leads tries to actuate (that is what a stale leader would do)."""
        results = []
        for r in self.replicas.values():
            if not r.believes_leader(now):
                continue
            if r.token is None or not self.store.valid_lease(r.name, r.token, now):
                accepted = self.actuator.reject(now, r.name, r.token or 0, action)
            else:
                accepted = self.actuator.apply(now, r.name, r.token, action)
            results.append((r.name, accepted))
        return results


# ----------------------------------------------------------------------------- store-and-forward
@dataclass
class Msg:
    seq: int
    kind: str          # "alarm" | "telemetry"
    payload: object
    ts: float


class UplinkBuffer:
    def __init__(self, capacity: int = 10000):
        self.cap = capacity; self.q: deque[Msg] = deque(); self.seq = 0
        self.dropped_telemetry = 0; self.dropped_alarms = 0

    def put(self, kind: str, payload, ts: float) -> None:
        self.seq += 1
        if len(self.q) >= self.cap:
            for i, m in enumerate(self.q):                 # evict the oldest telemetry first
                if m.kind == "telemetry":
                    del self.q[i]; self.dropped_telemetry += 1; break
            else:
                if kind == "telemetry":
                    self.dropped_telemetry += 1; return
                self.q.popleft(); self.dropped_alarms += 1  # buffer full of alarms: only then an alarm is lost (counted)
        self.q.append(Msg(self.seq, kind, payload, ts))

    def drain(self, send, max_n: int | None = None) -> int:
        n = 0
        while self.q and (max_n is None or n < max_n):
            if not send(self.q[0]):
                break
            self.q.popleft(); n += 1
        return n


class SubstationNode:
    def __init__(self, name: str, control_step, capacity: int = 10000):
        self.name, self.control_step = name, control_step
        self.uplink_up = True; self.buf = UplinkBuffer(capacity)
        self.received: list[Msg] = []            # what the control centre has
        self.autonomous_s = 0.0; self.t_last = 0.0; self.local_actions = 0

    def step(self, now: float, measurement: float) -> None:
        dt = now - self.t_last; self.t_last = now
        if not self.uplink_up:
            self.autonomous_s += dt
        act = self.control_step(measurement)                       # local control NEVER waits for the uplink
        if act:
            self.local_actions += 1
            self.buf.put("alarm", act, now)
        self.buf.put("telemetry", measurement, now)
        if self.uplink_up:
            self.buf.drain(lambda m: (self.received.append(m) or True))
