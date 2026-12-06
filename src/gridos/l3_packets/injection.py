"""Layer 1/3 — source injection tagging and dynamic allocation.

``tag_generation`` captures what every source is producing *now* (variable resources at their instantaneous
availability) and turns it into allocation entries with a kind/green/emission tag, ready to become packet headers.

``InjectionThrottle`` handles the full-grid case: when the corridor/network cannot take the offered injection,
it steps the sources down in a fixed order — first divert to storage nodes with charge headroom, then curtail
variable renewables (cheapest, fastest, no inertia loss), and only then synchronous units down to their minimum
(which would be the L4 dispatcher's call, so the throttle stops at ``p_min``).  Energy is accounted:
``offered = injected + to_storage + curtailed`` (tested).

Timing: this is a software decision (measured, sub-millisecond for tens of sources); a microsecond-level step-down
is a function of the inverter firmware / relay, which the throttle commands through ``l1_twin.pmu.SmartInverterDriver``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from gridos.common.types import GenKind
from gridos.l1_twin.area import Area
from gridos.l5_intel.carbon import EMISSION_FACTORS


@dataclass
class SourceTag:
    source: str
    kind: GenKind
    mw: float
    green: bool
    ef_g_per_kwh: float
    synchronous: bool


def tag_generation(area: Area) -> list[SourceTag]:
    """Instant capture of every online source (variable resources at p = p_max*avail*curtail, not nameplate)."""
    tags = []
    for g in area.generators:
        if not g.online:
            continue
        mw = g.p if g.p > 0 else (g.p_max * g.avail * g.curtail if not g.synchronous else g.p_set)
        tags.append(SourceTag(g.name, g.kind, float(mw), g.kind.renewable, EMISSION_FACTORS[g.kind], g.synchronous))
    return tags


@dataclass
class ThrottleResult:
    offered_mw: float
    limit_mw: float
    injected_mw: float
    to_storage_mw: float
    curtailed_mw: float
    per_source_mw: dict = field(default_factory=dict)
    storage_mw: dict = field(default_factory=dict)
    decision_us: float = 0.0
    limited: bool = False

    @property
    def balance_error_mw(self) -> float:
        return self.offered_mw - (self.injected_mw + self.to_storage_mw + self.curtailed_mw)


class InjectionThrottle:
    def __init__(self, restore_ramp_mw_s: float = 5.0):
        self.restore_ramp = restore_ramp_mw_s
        self._factor: dict[str, float] = {}

    def apply(self, area: Area, limit_mw: float, apply_to_area: bool = True) -> ThrottleResult:
        t0 = time.perf_counter()
        tags = tag_generation(area)
        offered = sum(t.mw for t in tags)
        excess = max(offered - limit_mw, 0.0)
        storage_mw: dict[str, float] = {}
        diverted = 0.0
        # 1) divert to storage (charge headroom)
        for b in area.batteries:
            if excess - diverted <= 1e-9:
                break
            take = min(b.headroom_down, excess - diverted)
            if take > 1e-9:
                storage_mw[b.name] = take
                diverted += take
                if apply_to_area:
                    b.command(-take)
        left = excess - diverted
        # 2) curtail variable renewables, largest first
        per = {t.source: t.mw for t in tags}
        curtailed = 0.0
        for t in sorted((x for x in tags if not x.synchronous), key=lambda x: -x.mw):
            if left <= 1e-9:
                break
            cut = min(t.mw, left)
            per[t.source] -= cut
            curtailed += cut
            left -= cut
            if apply_to_area:
                g = next(g for g in area.generators if g.name == t.source)
                g.curtail = max(0.0, (t.mw - cut) / max(g.p_max * g.avail, 1e-9))
                self._factor[t.source] = g.curtail
        # 3) synchronous units down to p_min as the last resort
        for t in sorted((x for x in tags if x.synchronous), key=lambda x: -x.mw):
            if left <= 1e-9:
                break
            g = next(g for g in area.generators if g.name == t.source)
            cut = min(max(t.mw - g.p_min, 0.0), left)
            per[t.source] -= cut
            curtailed += cut
            left -= cut
            if apply_to_area and cut > 0:
                g.p_set = max(g.p_min, g.p_set - cut)
        injected = offered - diverted - curtailed
        res = ThrottleResult(offered, limit_mw, injected, diverted, curtailed, per, storage_mw,
                             (time.perf_counter() - t0) * 1e6, excess > 0)
        return res

    def restore(self, area: Area, dt: float) -> None:
        """Ramp curtailed renewables back toward full availability (limits the step the grid sees)."""
        for g in area.generators:
            if not g.synchronous and g.curtail < 1.0:
                g.curtail = min(1.0, g.curtail + self.restore_ramp * dt / max(g.p_max * g.avail, 1e-9))
