"""Layer 4 — islanding logic (micro-grid splitting).

When a disturbance cannot be absorbed by rerouting, the planner chooses the *smallest connected
sector* containing the stressed zones whose isolation keeps the rest of the system inside its
reserve, then plans what happens inside the island (priority-ordered shedding, protected loads
last).  Candidates are connected zone subsets (enumerated up to ``max_nodes``); each is scored on

    island cost    = priority-shed cost of the island's own deficit (+ a large penalty for any unmet part)
    remainder risk = power the remainder loses by the cut, beyond its own reserve (infeasible if > reserve)
    size           = a small preference for isolating fewer zones

The zone data are whatever the caller supplies (``ZoneNet.from_network`` builds them from a power-flow
result); class mixes are assumptions unless the caller passes measured ones.  The planner decides, it
does not trip breakers: the kinetic loop turns an ``IslandPlan`` into commands.
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from gridos.l1_twin.powerflow import PD, PG, F_BUS, T_BUS, B_I, G_BUS, G_STATUS, RATE_A, Network, PFResult
from .priority_sched import DEFAULT_CLASSES, plan_shed

DEFAULT_MIX = {"residential": 0.35, "commercial": 0.20, "heavy_industry": 0.25, "hospital": 0.03,
               "transport": 0.07, "data_center": 0.05, "defence": 0.02, "ev_flexible": 0.03}


@dataclass
class ZoneNode:
    name: str
    gen_mw: float
    loads: dict                      # class -> MW
    reserve_mw: float = 0.0          # spinning/storage headroom that could absorb a loss
    country: str = ""

    @property
    def load_mw(self) -> float:
        return float(sum(self.loads.values()))


@dataclass
class ZoneNet:
    nodes: dict[str, ZoneNode]
    edges: list                      # (a, b, flow_a_to_b_mw, cap_mw)

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(self.nodes)
        for a, b, f, c in self.edges:
            g.add_edge(a, b, flow=f, cap=c)
        return g

    def node_net_export(self, name: str) -> float:
        tot = 0.0
        for a, b, f, _ in self.edges:
            if a == name:
                tot += f
            elif b == name:
                tot -= f
        return tot

    @classmethod
    def from_network(cls, net: Network, pf: PFResult, zones: list[list[int]], mix: dict | None = None,
                     reserve_frac: float = 0.05) -> "ZoneNet":
        mix = mix or DEFAULT_MIX
        ids = {int(b): i for i, b in enumerate(net.bus[:, B_I])}
        zone_of = {}
        for zi, z in enumerate(zones):
            for i in z:
                zone_of[i] = zi
        nodes = {}
        for zi, z in enumerate(zones):
            load = float(net.bus[z, PD].sum())
            gen = float(sum(g[PG] for g in net.gen if g[G_STATUS] > 0 and ids[int(g[G_BUS])] in set(z)))
            nodes[f"Z{zi}"] = ZoneNode(f"Z{zi}", gen, {k: load * v for k, v in mix.items()}, reserve_frac * max(gen, load))
        agg: dict[tuple, list] = {}
        for k, br in enumerate(net.branch):
            if br[10] == 0:
                continue
            a, b = zone_of[ids[int(br[F_BUS])]], zone_of[ids[int(br[T_BUS])]]
            if a == b:
                continue
            key, sgn = ((a, b), 1.0) if a < b else ((b, a), -1.0)
            e = agg.setdefault(key, [0.0, 0.0])
            e[0] += sgn * pf.p_from[k]
            e[1] += min(br[RATE_A], 1e5)
        edges = [(f"Z{a}", f"Z{b}", v[0], v[1]) for (a, b), v in agg.items()]
        return cls(nodes, edges)


@dataclass
class IslandPlan:
    island: frozenset
    cut_edges: list
    island_gen_mw: float
    island_load_mw: float
    island_deficit_mw: float
    island_surplus_mw: float
    shed_by_class: dict
    unmet_mw: float
    remainder_loss_mw: float
    remainder_reserve_mw: float
    remainder_load_frac: float
    feasible: bool
    score: float
    considered: int = 0
    note: str = ""


class IslandingPlanner:
    def __init__(self, net: ZoneNet, classes: dict | None = None, max_nodes: int = 8, unmet_penalty: float = 1e4,
                 max_candidates: int = 20000, keep: set | None = None, min_remainder_load_frac: float = 0.5):
        """``keep``: zones that must stay on the main grid.  ``min_remainder_load_frac``: the grid left behind must
        still carry at least this share of the total load (the point is to protect the main grid, not to island it)."""
        self.net, self.classes = net, classes or DEFAULT_CLASSES
        self.max_nodes, self.unmet_penalty, self.max_candidates = max_nodes, unmet_penalty, max_candidates
        self.keep, self.min_rem = set(keep or ()), min_remainder_load_frac
        self.g = net.graph()

    def _candidates(self, seed: frozenset):
        seen = {seed}
        frontier = [seed]
        yield seed
        n = 0
        while frontier:
            nxt = []
            for s in frontier:
                nbrs = set().union(*[set(self.g.neighbors(v)) for v in s]) - s
                for v in sorted(nbrs):
                    c = frozenset(s | {v})
                    if c in seen or len(c) > self.max_nodes or len(c) >= len(self.g):   # never isolate everything
                        continue
                    seen.add(c); nxt.append(c); yield c
                    n += 1
                    if n >= self.max_candidates:
                        return
            frontier = nxt

    def evaluate(self, S: frozenset) -> IslandPlan:
        net = self.net
        gen = sum(net.nodes[v].gen_mw for v in S)
        loads: dict[str, float] = {}
        for v in S:
            for k, p in net.nodes[v].loads.items():
                loads[k] = loads.get(k, 0.0) + p
        load = sum(loads.values())
        cut = [(a, b, f, c) for a, b, f, c in net.edges if (a in S) != (b in S)]
        export = sum((f if a in S else -f) for a, b, f, c in cut)     # island net export before the split (+ = exports)
        # after the split the island is balanced on its own: deficit = what it used to import
        deficit = max(load - gen, 0.0)
        surplus = max(gen - load, 0.0)
        plan = plan_shed(loads, deficit, self.classes)
        remainder_loss = abs(export)             # the remainder loses the island's export, or stops exporting into it
        rest = [v for v in net.nodes if v not in S]
        reserve = sum(net.nodes[v].reserve_mw for v in rest)      # symmetric up/down headroom assumption
        total = sum(n.load_mw for n in net.nodes.values())
        rem_frac = sum(net.nodes[v].load_mw for v in rest) / total if total > 0 else 0.0
        keep_ok = not (self.keep & set(S))
        over = max(remainder_loss - reserve, 0.0)
        feasible = over <= 1e-9 and rem_frac >= self.min_rem and keep_ok and plan.unmet_mw <= 1e-6
        bad = (0.0 if rem_frac >= self.min_rem else 1.0) + (0.0 if keep_ok else 1.0)
        score = plan.cost + self.unmet_penalty * (plan.unmet_mw + over + bad * 100.0) + 0.01 * len(S)
        return IslandPlan(S, cut, gen, load, deficit, surplus, plan.by_class, plan.unmet_mw, remainder_loss, reserve,
                          rem_frac, feasible, score)

    def plan(self, stressed: set[str]) -> IslandPlan:
        seed = frozenset(stressed)
        if not nx.is_connected(self.g.subgraph(seed)):
            raise ValueError("stressed zones must form a connected sector (add the zones between them)")
        best, cnt = None, 0
        for S in self._candidates(seed):
            cnt += 1
            p = self.evaluate(S)
            if best is None or p.score < best.score:
                best = p
        best.considered = cnt
        return best


def cascade_exposure(net: ZoneNet, cap_margin: float = 1.0) -> list:
    """Edges whose flow exceeds capacity x margin: the paths a cascade would take without islanding."""
    return [(a, b, f, c) for a, b, f, c in net.edges if abs(f) > c * cap_margin]
