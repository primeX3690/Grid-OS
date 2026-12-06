"""Layer 5 — macro carbon footprint and green-energy accounting (immutable audit).

Every settled packet records how much of its energy came from each generation kind.  The ledger is hash-chained (and can
be mirrored on the L2 DAG through ``publisher``), so the share of energy that was renewable, the energy-weighted
emission factor and the CO2 total can be audited and cannot be edited afterwards without breaking the chain.

Emission factors are the lifecycle medians in ``carbon.EMISSION_FACTORS``.  Selling carbon credits additionally needs an
accredited registry and methodology; this module provides the audited energy/emission record those require.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

from gridos.common.types import GenKind
from gridos.l2_mesh.crypto import canonical, sha3
from .carbon import EMISSION_FACTORS


@dataclass
class GreenEntry:
    packet_id: str
    mwh_by_kind: dict
    prev: str
    h: str = ""


@dataclass
class GreenAccount:
    publisher: Callable[[str, dict], object] | None = None
    entries: list = field(default_factory=list)

    @staticmethod
    def _hash(e: GreenEntry) -> str:
        return sha3(canonical([e.packet_id, {k: round(v, 9) for k, v in sorted(e.mwh_by_kind.items())}, e.prev]))

    def record(self, packet_id: str, mwh_by_kind: dict) -> GreenEntry:
        d = {(k.value if isinstance(k, GenKind) else str(k)): float(v) for k, v in mwh_by_kind.items() if v}
        prev = self.entries[-1].h if self.entries else "0" * 64
        e = GreenEntry(packet_id, d, prev)
        e.h = self._hash(e)
        self.entries.append(e)
        if self.publisher:
            self.publisher("green", {"pkt": packet_id, "h": e.h, "mwh": round(sum(d.values()), 6)})
        return e

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for e in self.entries:
            if e.prev != prev or e.h != self._hash(e):
                return False
            prev = e.h
        return True

    def totals(self) -> dict:
        t: dict[str, float] = defaultdict(float)
        for e in self.entries:
            for k, v in e.mwh_by_kind.items():
                t[k] += v
        return dict(t)

    def report(self) -> dict:
        t = self.totals()
        tot = sum(t.values())
        ren = sum(v for k, v in t.items() if GenKind(k).renewable)
        co2_t = sum(EMISSION_FACTORS[GenKind(k)] * v for k, v in t.items()) / 1000.0     # g/kWh == kg/MWh -> t
        return {"total_mwh": tot, "renewable_mwh": ren, "green_pct": 100.0 * ren / tot if tot else 0.0,
                "carbon_intensity_g_per_kwh": 1000.0 * co2_t / tot if tot else 0.0, "co2_t": co2_t,
                "by_kind_mwh": t, "chain_ok": self.verify_chain(), "entries": len(self.entries)}


def mix_from_area(area, hours: float = 1.0) -> dict:
    """Energy by generation kind over ``hours`` from an Area's present outputs."""
    out: dict = defaultdict(float)
    for g in area.generators:
        if g.p > 0:
            out[g.kind] += g.p * hours
    return dict(out)
