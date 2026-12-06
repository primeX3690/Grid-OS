"""Operator alarm lifecycle, flood suppression and topological correlation."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math


@dataclass
class Alarm:
    alarm_id: str
    asset_id: str
    kind: str
    timestamp: float
    severity: int = 2
    message: str = ""
    active: bool = True
    suppressed: bool = False
    suppressed_by: str | None = None


@dataclass
class AlarmManager:
    """Small deterministic alarm engine with explicit suppression audit records."""

    chatter_window_s: float = 10.0
    chatter_limit: int = 5
    downstream: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    active: dict[str, Alarm] = field(default_factory=dict)
    shelved_until: dict[str, float] = field(default_factory=dict)
    history: list[Alarm] = field(default_factory=list)
    suppression_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    _occurrences: dict[str, deque[float]] = field(default_factory=lambda: defaultdict(deque))

    def __post_init__(self) -> None:
        if self.chatter_window_s <= 0 or self.chatter_limit < 2:
            raise ValueError("chatter window must be positive and chatter_limit at least 2")

    def add_downstream(self, upstream_asset: str, downstream_asset: str) -> None:
        if not upstream_asset or not downstream_asset or upstream_asset == downstream_asset:
            raise ValueError("topology endpoints must be distinct non-empty asset IDs")
        self.downstream[upstream_asset].add(downstream_asset)

    def shelve(self, alarm_id: str, until: float) -> None:
        if not alarm_id or not math.isfinite(until) or until < 0:
            raise ValueError("alarm_id and non-negative shelving expiry are required")
        self.shelved_until[alarm_id] = until

    def unshelve(self, alarm_id: str) -> bool:
        return self.shelved_until.pop(alarm_id, None) is not None

    def _root_breaker(self, asset_id: str, timestamp: float) -> Alarm | None:
        ancestors = set()
        frontier = [asset_id]
        while frontier:
            node = frontier.pop()
            for parent, children in self.downstream.items():
                if node in children and parent not in ancestors:
                    ancestors.add(parent)
                    frontier.append(parent)
        roots = [
            alarm for alarm in self.active.values()
            if alarm.active and alarm.kind.lower() in {"breaker_trip", "breaker_open"}
            and alarm.asset_id in ancestors and alarm.timestamp <= timestamp
        ]
        return min(roots, key=lambda a: a.timestamp) if roots else None

    def raise_alarm(self, alarm_id: str, asset_id: str, kind: str, timestamp: float, severity: int = 2, message: str = "") -> Alarm | None:
        if not alarm_id or not asset_id or not kind or not math.isfinite(timestamp) or timestamp < 0 or severity < 0:
            raise ValueError("alarm identity, non-negative timestamp and severity are required")
        if alarm_id in self.active:
            return self.active[alarm_id]
        until = self.shelved_until.get(alarm_id)
        if until is not None and timestamp < until:
            self.suppression_counts["shelved"] += 1
            return None
        if until is not None:
            del self.shelved_until[alarm_id]

        if kind.lower() in {"low_voltage", "undervoltage"}:
            root = self._root_breaker(asset_id, timestamp)
            if root is not None:
                suppressed = Alarm(alarm_id, asset_id, kind, timestamp, severity, message, True, True, root.alarm_id)
                self.history.append(suppressed)
                self.suppression_counts["root_cause"] += 1
                return None

        recent = self._occurrences[alarm_id]
        while recent and timestamp - recent[0] > self.chatter_window_s:
            recent.popleft()
        recent.append(timestamp)
        if len(recent) > self.chatter_limit:
            self.suppression_counts["chattering"] += 1
            return None
        alarm = Alarm(alarm_id, asset_id, kind, timestamp, severity, message)
        self.active[alarm_id] = alarm
        self.history.append(alarm)
        return alarm

    def clear_alarm(self, alarm_id: str, timestamp: float) -> bool:
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("clear timestamp must be finite and non-negative")
        alarm = self.active.pop(alarm_id, None)
        if alarm is None:
            return False
        alarm.active = False
        alarm.timestamp = timestamp
        return True

    def status(self, now: float) -> dict:
        """Return operator counts and currently active alarms without mutating state."""
        return {
            "active": len(self.active),
            "shelved": sum(until > now for until in self.shelved_until.values()),
            "suppressed": dict(self.suppression_counts),
            "alarms": list(self.active.values()),
        }
