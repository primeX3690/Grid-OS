"""Link 3 — Layer 3 -> Layer 4: the local control interrupt.

Layer 4 polls Layer 3's routing result.  When a path overflows (utilisation >= ``overflow_util`` or demand left unmet),
Layer 4 interrupts with two commands, exactly the pair in the design note: ROUTE_CHANGE (derate the saturated corridor so
the router moves traffic to alternate loops) and STORAGE_TRIGGER (cover what routing cannot with local storage at the
destination).  The interrupt reports its own software latency and the before/after delivered power.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from gridos.l3_packets.router import EnergyRouter, RoutingResult
from gridos.l4_ai.kinetic import Command
from gridos.l4_ai.rerouting import DynamicRerouter
from gridos.l4_ai.storage_alloc import StorageAllocator


@dataclass
class InterruptReport:
    triggered: bool
    reason: str
    commands: list
    before: RoutingResult
    after: RoutingResult
    storage: dict = field(default_factory=dict)       # area -> Allocation
    latency_us: float = 0.0
    unmet_after_mw: float = 0.0

    @property
    def delivered_gain_mw(self) -> float:
        return self.after.delivered_mw - self.before.delivered_mw


class ControlInterrupt:
    def __init__(self, router: EnergyRouter, storage: dict[str, StorageAllocator] | None = None,
                 overflow_util: float = 0.98, derate_to: float = 0.85):
        self.router, self.rerouter = router, DynamicRerouter(router)
        self.storage, self.overflow_util, self.derate_to = storage or {}, overflow_util, derate_to

    def saturated(self, res: RoutingResult) -> list:
        sat = []
        for (a, b), f in res.edge_flow_mw.items():
            cap = self.router.cap[(a, b)]
            if cap > 0 and f / cap >= self.overflow_util:
                sat.append((a, b))
        return sat

    def poll(self, packets: list, surplus: dict, dt: float = 0.1) -> InterruptReport:
        t0 = time.perf_counter()
        before = self.router.route(packets, surplus)
        sat = self.saturated(before)
        unmet = sum(before.unmet.values())
        if not sat and unmet <= 1e-6:
            return InterruptReport(False, "routes healthy", [], before, before, {}, (time.perf_counter() - t0) * 1e6, 0.0)
        cmds, after = [], before
        reason = "overflow" if sat else "unmet demand"
        if sat:
            rr = self.rerouter.bypass(packets, surplus, [], derate={e: self.derate_to for e in sat})
            if rr.after.delivered_mw >= before.delivered_mw - 1e-6:
                after = rr.after
                for a, b in sat:
                    cmds.append(Command("ROUTE_CHANGE", f"{a}-{b}", self.derate_to, "path overflow"))
        stor = {}
        for dst, need in sorted(after.unmet.items(), key=lambda kv: -kv[1]):
            pkt = next((p for p in packets if p.packet_id == dst), None)
            area = pkt.dest if pkt else dst
            if area in self.storage and need > 1e-6:
                al = self.storage[area].allocate(need, dt)
                self.storage[area].apply(al)
                stor[area] = al
                cmds.append(Command("STORAGE_TRIGGER", area, al.covered_mw, "route cannot cover demand"))
        unmet_after = sum(after.unmet.values()) - sum(a.covered_mw for a in stor.values())
        return InterruptReport(True, reason, cmds, before, after, stor, (time.perf_counter() - t0) * 1e6, max(unmet_after, 0.0))
