"""Layer 3 — Energy Packet routing (Internet of Energy engine).

Packets (Source | Dest | Quantity | Priority) are routed over the physical tie
graph with priority-ordered, loss-aware, congestion-aware shortest paths and
successive augmentation (splitting across paths when a corridor saturates).
Cross-frequency / AC<->DC conversion is explicit through Tie.kind + efficiency.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx

from gridos.common.types import EnergyPacket, Priority
from gridos.l1_twin.grid import GridTwin, Tie


@dataclass
class Allocation:
    packet_id: str
    path: list[str]
    sent_mw: float
    delivered_mw: float

    @property
    def loss_mw(self) -> float:
        return self.sent_mw - self.delivered_mw


@dataclass
class RoutingResult:
    allocations: list[Allocation] = field(default_factory=list)
    unmet: dict[str, float] = field(default_factory=dict)
    edge_flow_mw: dict[tuple[str, str], float] = field(default_factory=dict)  # sending-end flow
    source_used_mw: dict[str, float] = field(default_factory=dict)

    @property
    def delivered_mw(self) -> float:
        return sum(a.delivered_mw for a in self.allocations)

    @property
    def sent_mw(self) -> float:
        return sum(a.sent_mw for a in self.allocations)

    @property
    def loss_mw(self) -> float:
        return self.sent_mw - self.delivered_mw


class EnergyRouter:
    def __init__(self, twin: GridTwin, congestion_alpha: float = 0.5):
        self.twin, self.alpha = twin, congestion_alpha
        self.cap: dict[tuple[str, str], float] = {}
        self.eff: dict[tuple[str, str], float] = {}
        self.g = nx.DiGraph()
        for t in twin.ties:
            e = t.efficiency()
            for u, v in ((t.a, t.b), (t.b, t.a)):
                self.cap[(u, v)], self.eff[(u, v)] = t.capacity_mw, e
                self.g.add_edge(u, v)

    def _path(self, src: str, dst: str, resid, flows):
        def w(u, v, _d):
            if resid[(u, v)] < 1e-6:
                return None
            util = flows[(u, v)] / self.cap[(u, v)]
            return -math.log(self.eff[(u, v)]) + self.alpha * util * 0.01
        try:
            return nx.dijkstra_path(self.g, src, dst, weight=w)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def route(self, packets: list[EnergyPacket], surplus: dict[str, float],
              green_surplus: dict[str, float] | None = None, now_s: float = 0.0) -> RoutingResult:
        resid = dict(self.cap)
        flows: dict = defaultdict(float)
        src_left = dict(surplus)
        green_left = dict(green_surplus) if green_surplus is not None else None
        res = RoutingResult()
        for pkt in sorted(packets, key=lambda p: (int(p.priority), p.created_s)):
            if pkt.expired(now_s):
                res.unmet[pkt.packet_id] = pkt.power_mw
                continue
            need = pkt.power_mw
            while need > 1e-6:
                budget = (green_left if (pkt.green_only and green_left is not None) else src_left).get(pkt.source, 0.0)
                budget = min(budget, src_left.get(pkt.source, 0.0))
                if budget < 1e-6:
                    break
                path = self._path(pkt.source, pkt.dest, resid, flows) if pkt.source != pkt.dest else None
                if not path:
                    break
                edges = list(zip(path, path[1:]))
                prefix, prod = [], 1.0
                for e in edges:
                    prefix.append(prod)
                    prod *= self.eff[e]
                s_cap = min(resid[e] / p for e, p in zip(edges, prefix))
                s = min(need / prod, s_cap, budget)
                if s < 1e-6:
                    break
                for e, p in zip(edges, prefix):
                    resid[e] -= s * p
                    flows[e] += s * p
                src_left[pkt.source] -= s
                if green_left is not None and pkt.green_only:
                    green_left[pkt.source] -= s
                need -= s * prod
                res.allocations.append(Allocation(pkt.packet_id, path, s, s * prod))
                res.source_used_mw[pkt.source] = res.source_used_mw.get(pkt.source, 0.0) + s
            if need > 1e-6:
                res.unmet[pkt.packet_id] = need
        res.edge_flow_mw = {e: f for e, f in flows.items() if f > 1e-9}
        return res

    def apply(self, result: RoutingResult) -> None:
        """Write net scheduled tie power into every area (import +, export -)."""
        net: dict[str, float] = defaultdict(float)
        for (u, v), f in result.edge_flow_mw.items():
            net[u] -= f
            net[v] += f * self.eff[(u, v)]
        for name, area in self.twin.areas.items():
            area.tie_import_mw = net.get(name, 0.0)
