"""Layer 4 — autonomous peer-to-peer balancing between edge nodes.

Each node knows only its own balance and its neighbours' *heights* and link residuals.  Nodes cooperate by
push-relabel (a local max-flow algorithm): a node with excess (a surplus it has promised, or a deficit it has to
find) pushes to a lower neighbour when a link has residual, otherwise relabels itself one above its lowest
residual neighbour.  There is no coordinator: the synchronous loop below only advances time.  On termination the
traded flows equal a maximum feasible transfer (tested against a centralised max-flow solver).

Trades are returned as (seller, buyer, MW) and can be turned into energy packets (``to_packets``) for L3/L2.
Line losses are not modelled in the push-relabel step (flows are sending-end); ``deliver`` applies them afterwards.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from gridos.common.types import EnergyPacket, Priority


@dataclass
class P2PResult:
    trades: list                      # (src, dst, mw) per direct hop actually used (flow decomposition not required)
    edge_flow: dict                   # (a, b) -> net MW a->b
    matched_mw: float
    unmet_mw: dict
    unused_surplus_mw: dict
    rounds: int
    pushes: int


class DistributedBalancer:
    def __init__(self, caps: dict, max_rounds: int = 100000):
        """caps: {(a, b): capacity_mw} for undirected links (either direction may carry up to the capacity)."""
        self.caps = {}
        self.nbrs: dict[str, set] = defaultdict(set)
        for (a, b), c in caps.items():
            self.caps[(a, b)] = c
            self.caps[(b, a)] = c
            self.nbrs[a].add(b)
            self.nbrs[b].add(a)
        self.max_rounds = max_rounds

    def solve(self, balance_mw: dict) -> P2PResult:
        """balance_mw: node -> surplus (+) / deficit (-).  Works on a virtual source S / sink T that are just each
        node's own promise (surplus) and need (deficit)."""
        nodes = sorted(set(self.nbrs) | set(balance_mw))
        S, T = "_S", "_T"
        cap: dict = defaultdict(float)
        for k, v in self.caps.items():
            cap[k] = v
        for n, b in balance_mw.items():
            if b > 0:
                cap[(S, n)] = b
            elif b < 0:
                cap[(n, T)] = -b
        adj: dict[str, set] = defaultdict(set)
        for (a, b) in list(cap):
            adj[a].add(b); adj[b].add(a)
        flow: dict = defaultdict(float)
        def resid(a, b):
            return cap[(a, b)] - flow[(a, b)] + 0.0 if (a, b) in cap else 0.0
        allnodes = nodes + [S, T]
        h = {n: 0 for n in allnodes}
        h[S] = len(allnodes)
        ex = defaultdict(float)
        for n, b in balance_mw.items():
            if b > 0:
                flow[(S, n)] = b; flow[(n, S)] = -b; ex[n] += b
        pushes = rounds = 0
        eps = 1e-9
        active = [n for n in nodes if ex[n] > eps]
        while active and rounds < self.max_rounds:
            rounds += 1
            nxt = []
            for u in active:
                while ex[u] > eps:
                    pushed = False
                    for v in sorted(adj[u]):
                        r = (cap[(u, v)] if (u, v) in cap else 0.0) - flow[(u, v)]
                        if r > eps and h[u] == h[v] + 1:
                            d = min(ex[u], r)
                            flow[(u, v)] += d; flow[(v, u)] -= d
                            ex[u] -= d; ex[v] += d
                            pushes += 1; pushed = True
                            if v not in (S, T) and ex[v] > eps and v not in nxt:
                                nxt.append(v)
                            if ex[u] <= eps:
                                break
                    if ex[u] > eps and not pushed:
                        hs = [h[v] for v in adj[u] if ((cap[(u, v)] if (u, v) in cap else 0.0) - flow[(u, v)]) > eps]
                        if not hs:
                            break
                        h[u] = min(hs) + 1
                if ex[u] > eps:
                    nxt.append(u)
            active = [n for n in dict.fromkeys(nxt) if ex[n] > eps and h[n] < 2 * len(allnodes)]
        matched = sum(flow[(n, T)] for n in nodes if (n, T) in cap)
        # excess still sitting at nodes after height cap flows back to the source in textbook push-relabel; we only report
        edge_flow = {}
        for (a, b), f in flow.items():
            if a in (S, T) or b in (S, T) or f <= eps:
                continue
            edge_flow[(a, b)] = f
        # cancel opposite flows (net)
        for (a, b) in list(edge_flow):
            if (b, a) in edge_flow and a < b:
                m = min(edge_flow[(a, b)], edge_flow[(b, a)])
                edge_flow[(a, b)] -= m; edge_flow[(b, a)] -= m
        edge_flow = {k: v for k, v in edge_flow.items() if v > eps}
        unmet = {n: -b - flow[(n, T)] for n, b in balance_mw.items() if b < 0 and -b - flow[(n, T)] > eps}
        trades = [(a, b, f) for (a, b), f in sorted(edge_flow.items())]
        # surplus actually exported by each seller = net outflow
        net_out = defaultdict(float)
        for (a, b), f in edge_flow.items():
            net_out[a] += f; net_out[b] -= f
        unused = {n: b - net_out[n] for n, b in balance_mw.items() if b > 0 and b - net_out[n] > eps}
        return P2PResult(trades, edge_flow, matched, unmet, unused, rounds, pushes)


def to_packets(res: P2PResult, balance_mw: dict, duration_s: float = 900.0, now_s: float = 0.0) -> list[EnergyPacket]:
    """One packet per source->sink pair after decomposing the flow greedily along the traded hops."""
    import networkx as nx
    g = nx.DiGraph()
    for (a, b), f in res.edge_flow.items():
        g.add_edge(a, b, f=f)
    left = {k: v for k, v in res.edge_flow.items()}
    pkts = []
    sources = [n for n, b in balance_mw.items() if b > 0]
    sinks = {n: -b - res.unmet_mw.get(n, 0.0) for n, b in balance_mw.items() if b < 0}
    for s in sources:
        while True:
            # find a path with residual flow from s to any unfilled sink
            tgt = [t for t, need in sinks.items() if need > 1e-9]
            path = None
            for t in tgt:
                try:
                    cand = nx.shortest_path(g, s, t, weight=None)
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                if all(left.get((a, b), 0.0) > 1e-9 for a, b in zip(cand, cand[1:])):
                    path = cand; break
            if not path:
                break
            amt = min(min(left[(a, b)] for a, b in zip(path, path[1:])), sinks[path[-1]])
            for a, b in zip(path, path[1:]):
                left[(a, b)] -= amt
            sinks[path[-1]] -= amt
            pkts.append(EnergyPacket(s, path[-1], amt, duration_s, Priority.NORMAL, now_s))
    return pkts
