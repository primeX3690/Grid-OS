"""National monitoring: hierarchical status roll-up and alarm management (design note: real-time grid monitoring).

``Registry`` keeps the latest value/quality/time of every point with its place in substation -> region -> national; staleness is detected
from the age of the last sample (a silent device is an alarm, not a missing number). ``AlarmManager`` is an ISA-18.2-style state machine
(normal, active-unacknowledged, active-acknowledged, returned-unacknowledged) with shelving, de-duplication and a flood guard that
collapses the alarms of one substation into a single parent alarm when more than ``flood_n`` arrive within ``flood_s``.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass
class Point:
    name: str
    substation: str
    region: str
    low: float | None = None
    high: float | None = None
    stale_s: float = 10.0
    value: float | None = None
    ts: float = 0.0
    quality: str = "good"


class Registry:
    def __init__(self) -> None:
        self.points: dict[str, Point] = {}

    def add(self, p: Point) -> None:
        self.points[p.name] = p

    def update(self, name: str, value: float, ts: float, quality: str = "good") -> str | None:
        """Returns 'high' / 'low' when the new value breaches a limit, else None."""
        p = self.points[name]
        p.value, p.ts, p.quality = value, ts, quality
        if quality != "good":
            return None
        if p.high is not None and value > p.high:
            return "high"
        if p.low is not None and value < p.low:
            return "low"
        return None

    def stale(self, now: float) -> list[str]:
        return [p.name for p in self.points.values() if now - p.ts > p.stale_s]

    def rollup(self, now: float) -> dict:
        out: dict = {"national": {"points": 0, "stale": 0, "bad_quality": 0}, "regions": {}}
        for p in self.points.values():
            r = out["regions"].setdefault(p.region, {"points": 0, "stale": 0, "bad_quality": 0, "substations": {}})
            s = r["substations"].setdefault(p.substation, {"points": 0, "stale": 0, "bad_quality": 0})
            stale = now - p.ts > p.stale_s
            for d in (out["national"], r, s):
                d["points"] += 1; d["stale"] += stale; d["bad_quality"] += p.quality != "good"
        return out


class AlarmState:
    NORMAL, ACTIVE_UNACK, ACTIVE_ACK, RTN_UNACK = "normal", "active_unack", "active_ack", "returned_unack"


@dataclass
class Alarm:
    key: str
    state: str = AlarmState.NORMAL
    since: float = 0.0
    count: int = 0
    shelved_until: float = 0.0
    parent: str | None = None


class AlarmManager:
    def __init__(self, flood_n: int = 10, flood_s: float = 10.0):
        self.alarms: dict[str, Alarm] = {}
        self.flood_n, self.flood_s = flood_n, flood_s
        self.recent: dict[str, deque] = defaultdict(deque)
        self.events: list[tuple[float, str, str]] = []

    def raise_(self, key: str, now: float, group: str | None = None) -> str:
        a = self.alarms.setdefault(key, Alarm(key))
        if now < a.shelved_until:
            return "shelved"
        if a.state in (AlarmState.ACTIVE_UNACK, AlarmState.ACTIVE_ACK):
            a.count += 1; return "duplicate"
        a.state, a.since, a.count = AlarmState.ACTIVE_UNACK, now, a.count + 1
        self.events.append((now, key, "raised"))
        if group:
            q = self.recent[group]; q.append(now)
            while q and now - q[0] > self.flood_s:
                q.popleft()
            if len(q) > self.flood_n:
                pk = f"FLOOD:{group}"
                parent = self.alarms.setdefault(pk, Alarm(pk))
                if parent.state == AlarmState.NORMAL:
                    parent.state, parent.since = AlarmState.ACTIVE_UNACK, now; self.events.append((now, pk, "raised"))
                a.parent = pk
        return "raised"

    def ack(self, key: str, now: float) -> None:
        a = self.alarms[key]
        if a.state == AlarmState.ACTIVE_UNACK:
            a.state = AlarmState.ACTIVE_ACK
        elif a.state == AlarmState.RTN_UNACK:
            a.state = AlarmState.NORMAL
        self.events.append((now, key, "ack"))

    def clear(self, key: str, now: float) -> None:
        a = self.alarms.get(key)
        if a is None:
            return
        if a.state == AlarmState.ACTIVE_ACK:
            a.state = AlarmState.NORMAL
        elif a.state == AlarmState.ACTIVE_UNACK:
            a.state = AlarmState.RTN_UNACK
        self.events.append((now, key, "returned"))

    def shelve(self, key: str, until: float) -> None:
        self.alarms.setdefault(key, Alarm(key)).shelved_until = until

    def presented(self) -> list[str]:
        """What an operator sees: active alarms, with flood children hidden behind their parent."""
        hidden = {a.key for a in self.alarms.values() if a.parent and self.alarms.get(a.parent) and self.alarms[a.parent].state != AlarmState.NORMAL}
        return sorted(a.key for a in self.alarms.values() if a.state != AlarmState.NORMAL and a.key not in hidden)
