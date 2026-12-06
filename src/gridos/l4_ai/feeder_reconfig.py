"""Distribution feeder reconfiguration with remote-controlled switches (design note: balance load between neighbouring feeders from the control centre).

This is the control action a centre CAN take on existing infrastructure when some sectionalising / tie switches are remote-controlled (RMUs with an RTU): change which
normally-open tie is closed and which section switch is opened, so a part of a feeder is fed from its neighbour. The model: a radial network (a spanning tree rooted at the
substations), the DistFlow branch-flow equations by backward/forward sweep (P, Q, V^2), and an exhaustive search over which switches are open (small networks; the
standard branch-exchange heuristic for large ones is the next step). Constraints: radiality, every load served, voltage band, branch current ratings. Objectives:
minimum loss or minimum maximum-feeder loading. ``switching_plan`` orders the operations make-before-break (close the tie, then open the section) when the paralleling
is allowed, otherwise break-before-make with the outage it causes reported. It balances LOAD BETWEEN FEEDERS; it cannot rebalance PHASES inside a transformer (``phase_balance``).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass


@dataclass
class Branch:
    name: str
    a: str
    b: str
    r_ohm: float
    x_ohm: float
    rating_a: float = 400.0
    closed: bool = True
    remote: bool = True            # can the centre operate this switch?


@dataclass
class Net:
    kv: float
    loads: dict                    # node -> (kW, kvar)
    sources: list                  # substation bus names (all at the same voltage)
    branches: list
    v_min: float = 0.95

    def nodes(self):
        s = set(self.sources)
        for b in self.branches:
            s.add(b.a); s.add(b.b)
        return s


def _tree(net: Net, closed: set):
    """-> (parent, order) if the closed set is a radial forest in which every node reaches a source, else None."""
    adj = {}
    for b in net.branches:
        if b.name in closed:
            adj.setdefault(b.a, []).append((b.b, b)); adj.setdefault(b.b, []).append((b.a, b))
    parent = {s: None for s in net.sources}; order = []; seen = set(net.sources); stack = list(net.sources)
    edges = 0
    while stack:
        u = stack.pop()
        for v, br in adj.get(u, []):
            if v in seen:
                if parent.get(u) is not None and parent[u][0] == v and parent[u][1] is br:
                    continue
                if v in net.sources and u in net.sources:
                    return None
                if parent.get(v) is not None and parent[v][1] is br:
                    continue
                if parent.get(u) is not None and parent[u][1] is br:
                    continue
                return None                                       # a loop (or two sources joined): not radial
            seen.add(v); parent[v] = (u, br); order.append(v); stack.append(v); edges += 1
    if seen != net.nodes() or edges != len(net.nodes()) - len(net.sources) or len([1 for b in net.branches if b.name in closed]) != edges:
        return None
    return parent, order


def flow(net: Net, closed: set):
    t = _tree(net, closed)
    if t is None:
        return None
    parent, order = t
    p = {n: net.loads.get(n, (0.0, 0.0))[0] * 1e3 for n in net.nodes()}; q = {n: net.loads.get(n, (0.0, 0.0))[1] * 1e3 for n in net.nodes()}
    loss = {}; Pbr = {}; Qbr = {}
    for n in reversed(order):                                     # backward sweep: branch flows incl. losses at nominal voltage
        u, br = parent[n]
        Vn = (net.kv * 1e3) ** 2 / 3.0 * 3.0 / 3.0
        v2 = (net.kv * 1e3) ** 2
        pl = br.r_ohm * (p[n] ** 2 + q[n] ** 2) / v2; ql = br.x_ohm * (p[n] ** 2 + q[n] ** 2) / v2
        Pbr[br.name], Qbr[br.name] = p[n] + pl, q[n] + ql; loss[br.name] = pl
        p[u] += p[n] + pl; q[u] += q[n] + ql
    v2 = {s: (net.kv * 1e3) ** 2 for s in net.sources}; vmin = 1.0; cur = {}
    for n in order:                                               # forward sweep: voltage
        u, br = parent[n]; P, Q = Pbr[br.name], Qbr[br.name]
        v2[n] = v2[u] - 2 * (br.r_ohm * P + br.x_ohm * Q) + (br.r_ohm ** 2 + br.x_ohm ** 2) * (P ** 2 + Q ** 2) / v2[u]
        vmin = min(vmin, (max(v2[n], 0.0) / (net.kv * 1e3) ** 2) ** 0.5)
        cur[br.name] = (P ** 2 + Q ** 2) ** 0.5 / (3 ** 0.5 * net.kv * 1e3 * ((v2[n] / (net.kv * 1e3) ** 2) ** 0.5 if v2[n] > 0 else 1))
    src_load = {s: 0.0 for s in net.sources}
    for n in net.sources:
        src_load[n] = p[n] / 1e3
    return {"loss_kw": sum(loss.values()) / 1e3, "v_min_pu": vmin, "currents_a": cur, "source_kw": src_load, "parent": {n: (parent[n][0], parent[n][1].name) for n in order}}


def feasible(net: Net, res) -> bool:
    return res is not None and res["v_min_pu"] >= net.v_min and all(res["currents_a"][b.name] <= b.rating_a + 1e-9 for b in net.branches if b.name in res["currents_a"])


def reconfigure(net: Net, objective: str = "loss", only_remote: bool = True) -> dict:
    names = [b.name for b in net.branches]
    n_open = len(net.branches) - (len(net.nodes()) - len(net.sources))
    base_closed = {b.name for b in net.branches if b.closed}
    base = flow(net, base_closed)
    best = None; tried = 0
    for opened in itertools.combinations(names, n_open):
        closed = set(names) - set(opened)
        if only_remote:                                           # a switch that changes state must be remote-controlled
            changed = closed ^ base_closed
            if any(not next(b for b in net.branches if b.name == c).remote for c in changed):
                continue
        res = flow(net, closed); tried += 1
        if not feasible(net, res):
            continue
        key = res["loss_kw"] if objective == "loss" else max(res["source_kw"].values())
        if best is None or key < best[0] - 1e-12:
            best = (key, closed, res)
    return {"base": base, "base_open": sorted(set(names) - base_closed), "best": None if best is None else best[2], "best_open": None if best is None else sorted(set(names) - best[1]),
            "configurations_tried": tried, "improved": best is not None and base is not None and (best[0] < (base["loss_kw"] if objective == "loss" else max(base["source_kw"].values())) - 1e-9)}


def switching_plan(net: Net, base_open: list, new_open: list, allow_parallel: bool = True) -> dict:
    close = [b for b in base_open if b not in new_open]; opn = [b for b in new_open if b not in base_open]
    ops = []
    if allow_parallel:
        ops += [("close", b) for b in close] + [("open", b) for b in opn]          # make before break: no customer is dropped
        outage = False
    else:
        ops += [("open", b) for b in opn] + [("close", b) for b in close]
        outage = bool(opn)                                                           # the section is dead between the two operations
    return {"operations": ops, "momentary_outage": outage}
