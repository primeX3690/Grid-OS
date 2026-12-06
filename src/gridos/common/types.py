"""Shared domain types: energy packets, priorities, generation kinds."""
from __future__ import annotations

import enum
import itertools
from dataclasses import dataclass, field

_counter = itertools.count(1)


class Priority(enum.IntEnum):
    """Lower value = served first (and shed last)."""
    CRITICAL = 0      # hospitals, water, defence, telecom
    ESSENTIAL = 1     # transport, industry-critical
    NORMAL = 2        # residential / commercial
    DEFERRABLE = 3    # EV charging, flexible industry


class GenKind(str, enum.Enum):
    THERMAL = "thermal"
    GAS = "gas"
    HYDRO = "hydro"
    NUCLEAR = "nuclear"
    SOLAR = "solar"
    WIND = "wind"

    @property
    def synchronous(self) -> bool:
        return self in (GenKind.THERMAL, GenKind.GAS, GenKind.HYDRO, GenKind.NUCLEAR)

    @property
    def renewable(self) -> bool:
        return self in (GenKind.SOLAR, GenKind.WIND, GenKind.HYDRO)


@dataclass
class EnergyPacket:
    """Layer-3 unit of routed energy: Source | Dest | Quantity | Priority."""
    source: str
    dest: str
    power_mw: float                 # requested delivered power at destination
    duration_s: float = 900.0
    priority: Priority = Priority.NORMAL
    created_s: float = 0.0
    ttl_s: float = 3600.0
    green_only: bool = False
    packet_id: str = field(default_factory=lambda: f"pkt-{next(_counter):08d}")

    @property
    def quantity_mwh(self) -> float:
        return self.power_mw * self.duration_s / 3600.0

    def expired(self, now_s: float) -> bool:
        return now_s - self.created_s > self.ttl_s
