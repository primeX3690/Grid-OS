"""Layer 3/4 — dynamic rerouting execution.

Takes a set of corridors that must be bypassed (line out of band, predicted phase deviation, overload)
and re-runs the packet router with those corridors removed, so traffic moves to alternate loops with
the same priority order, loss awareness and capacity limits.  The compute time is measured so the
"within milliseconds" claim is a number, not an adjective (software only; loopback, no network).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

from gridos.common.types import EnergyPacket
from gridos.l3_packets.router import EnergyRouter, RoutingResult


@dataclass
class RerouteResult:
    blocked: list
    before: RoutingResult
    after: RoutingResult
    compute_ms: float
    moved_packets: list = field(default_factory=list)       # packet ids whose path changed
    max_utilisation: float = 0.0
    fully_served: bool = True

    @property
    def delivered_change_mw(self) -> float:
        return self.after.delivered_mw - self.before.delivered_mw


class DynamicRerouter:
    def __init__(self, router: EnergyRouter):
        self.router = router

    def blocked_router(self, blocked: list[tuple[str, str]], derate: dict | None = None) -> EnergyRouter:
        """Router copy with ``blocked`` corridors removed and ``derate`` {(a, b): fraction} corridors limited."""
        r2 = copy.copy(self.router)
        r2.cap = dict(self.router.cap)
        for a, b in blocked:
            r2.cap[(a, b)] = 0.0
            r2.cap[(b, a)] = 0.0
        for (a, b), frac in (derate or {}).items():
            r2.cap[(a, b)] = self.router.cap[(a, b)] * frac
            r2.cap[(b, a)] = self.router.cap[(b, a)] * frac
        return r2

    @staticmethod
    def _paths(res: RoutingResult) -> dict:
        d: dict = {}
        for a in res.allocations:
            d.setdefault(a.packet_id, []).append(tuple(a.path))
        return {k: sorted(v) for k, v in d.items()}

    def bypass(self, packets: list[EnergyPacket], surplus: dict, blocked: list[tuple[str, str]],
               green_surplus: dict | None = None, now_s: float = 0.0, derate: dict | None = None) -> RerouteResult:
        before = self.router.route(packets, surplus, green_surplus, now_s)
        r2 = self.blocked_router(blocked, derate)
        t0 = time.perf_counter()
        after = r2.route(packets, surplus, green_surplus, now_s)
        ms = (time.perf_counter() - t0) * 1000.0
        pb, pa = self._paths(before), self._paths(after)
        moved = [k for k in pa if pb.get(k) != pa[k]]
        util = 0.0
        for e, f in after.edge_flow_mw.items():
            c = self.router.cap[e]
            if c > 0:
                util = max(util, f / c)
        return RerouteResult(list(blocked), before, after, ms, moved, util, not after.unmet)
