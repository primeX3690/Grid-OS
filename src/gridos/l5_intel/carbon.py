"""Layer 5 — real-time carbon accounting on routed energy packets.

Methodology here is a *demonstration baseline-and-credit* scheme (avoided
emissions vs destination grid average, lifecycle emission factors). Issuing
tradable credits in practice requires an accredited registry/methodology
(e.g. Verra, Gold Standard, Article 6.4). Entries are hash-chained and can be
mirrored onto the Layer-2 DAG through `publisher`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from gridos.common.types import GenKind
from gridos.l2_mesh.crypto import canonical, sha3

# lifecycle gCO2e/kWh (IPCC AR5 medians, rounded)
EMISSION_FACTORS = {GenKind.THERMAL: 820.0, GenKind.GAS: 490.0, GenKind.NUCLEAR: 12.0,
                    GenKind.HYDRO: 24.0, GenKind.SOLAR: 48.0, GenKind.WIND: 11.0}


def mix_ef(mix_mw: dict[GenKind, float]) -> float:
    tot = sum(mix_mw.values())
    return sum(EMISSION_FACTORS[k] * v for k, v in mix_mw.items()) / tot if tot > 0 else 0.0


@dataclass
class CarbonEntry:
    packet_id: str
    source: str
    dest: str
    delivered_mwh: float
    source_ef: float
    dest_ef: float
    avoided_t: float
    prev_hash: str
    entry_hash: str = ""


@dataclass
class CarbonLedger:
    publisher: Callable[[str, dict], object] | None = None
    entries: list = field(default_factory=list)

    def record(self, packet_id: str, source: str, dest: str, delivered_mw: float, duration_s: float,
               source_ef: float, dest_ef: float) -> CarbonEntry:
        mwh = delivered_mw * duration_s / 3600.0
        avoided = max(dest_ef - source_ef, 0.0) * mwh / 1000.0       # g/kWh == kg/MWh -> tonnes
        prev = self.entries[-1].entry_hash if self.entries else "0" * 64
        e = CarbonEntry(packet_id, source, dest, mwh, source_ef, dest_ef, avoided, prev)
        e.entry_hash = sha3(canonical([e.packet_id, e.source, e.dest, round(e.delivered_mwh, 6),
                                       e.source_ef, e.dest_ef, round(e.avoided_t, 6), e.prev_hash]))
        self.entries.append(e)
        if self.publisher:
            self.publisher("carbon", {"pkt": packet_id, "avoided_t": round(avoided, 4), "h": e.entry_hash})
        return e

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for e in self.entries:
            h = sha3(canonical([e.packet_id, e.source, e.dest, round(e.delivered_mwh, 6),
                                e.source_ef, e.dest_ef, round(e.avoided_t, 6), e.prev_hash]))
            if e.prev_hash != prev or h != e.entry_hash:
                return False
            prev = h
        return True

    @property
    def total_avoided_t(self) -> float:
        return sum(e.avoided_t for e in self.entries)
