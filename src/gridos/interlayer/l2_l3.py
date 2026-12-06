"""Link 2 — Layer 2 -> Layer 3: the secure packet validator.

Layer 3 never reads raw field data.  It builds its picture of the network (areas' surplus/deficit, ties) from *ledger
transactions* of the local replica, and uses a record only if

* it is in the ledger (signature, issuer and replay checks already passed there),
* its issuer is not quarantined and the record is fresh (``max_age_s``),
* (optional) it is confirmed: cumulative weight >= ``confirm_weight`` (other transactions approve it).

Valid records become energy packets (Source | Dest | Quantity | Priority) with sealed, signed headers.  If a destination's
control path through the mesh is gone, the validator asks Layer 2 for an alternate node-discovery path
(``alternate_path``) and withholds the packet only when none exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from gridos.common.types import Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.grid import GridTwin, Tie
from gridos.l2_mesh.mesh import MeshNetwork
from gridos.l3_packets.header import GpsClock, ProtocolRegistry, header_for
from gridos.l3_packets.planner import plan_packets_from_balances
from gridos.l3_packets.router import EnergyRouter


@dataclass
class LedgerPicture:
    surplus: dict
    deficit: dict
    ties: list
    used: int
    rejected: dict = field(default_factory=dict)


def ledger_picture(mesh: MeshNetwork, reader: str, now: float, max_age_s: float = 5.0, confirm_weight: int = 0) -> LedgerPicture:
    """Latest valid ``area_state`` per area and the ``topology`` record, read from node ``reader``'s replica."""
    led = mesh.nodes[reader].ledger
    latest: dict[str, tuple] = {}
    topo = None
    rej = {"quarantined": 0, "stale": 0, "unconfirmed": 0}
    for tx in led.txs.values():
        if tx.issuer in led.quarantined:
            rej["quarantined"] += 1
            continue
        if now - tx.ts > max_age_s and tx.kind == "area_state":
            rej["stale"] += 1
            continue
        if confirm_weight and led.cumulative_weight(tx.tx_id) < confirm_weight:
            rej["unconfirmed"] += 1
            continue
        if tx.kind == "area_state":
            a = tx.payload["area"]
            if a not in latest or tx.ts > latest[a][0]:
                latest[a] = (tx.ts, tx.payload)
        elif tx.kind == "topology":
            if topo is None or tx.ts > topo[0]:
                topo = (tx.ts, tx.payload)
    surplus, deficit = {}, {}
    for a, (_, p) in latest.items():
        bal = float(p["gen_mw"]) - float(p["load_mw"]) - float(p.get("reserve_mw", 0.0))
        (surplus if bal >= 0 else deficit)[a] = abs(bal)
    ties = topo[1]["ties"] if topo else []
    return LedgerPicture(surplus, deficit, ties, len(latest), rej)


def alternate_path(mesh: MeshNetwork, a: str, b: str) -> list | None:
    """Layer 2's answer when a corridor's control path is cut: a route through *alive* nodes, or None."""
    g = mesh.g.subgraph([n for n, x in mesh.nodes.items() if x.alive])
    try:
        return nx.shortest_path(g, a, b)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


class SecurePacketValidator:
    def __init__(self, mesh: MeshNetwork, reader: str, registry: ProtocolRegistry | None = None, clock: GpsClock | None = None):
        self.mesh, self.reader = mesh, reader
        self.reg, self.clock = registry or ProtocolRegistry(), clock or GpsClock()
        self.seq = 0

    def packets(self, now: float, duration_s: float = 900.0, max_age_s: float = 5.0, confirm_weight: int = 0,
                priority: Priority = Priority.NORMAL) -> dict:
        pic = ledger_picture(self.mesh, self.reader, now, max_age_s, confirm_weight)
        twin = GridTwin()
        names = set(pic.surplus) | set(pic.deficit) | {x for t in pic.ties for x in (t["a"], t["b"])}
        for n in sorted(names):
            twin.add_area(Area(n))
        withheld, kept_ties = [], []
        for t in pic.ties:
            if t["a"] in self.mesh.nodes and t["b"] in self.mesh.nodes and alternate_path(self.mesh, t["a"], t["b"]) is None:
                withheld.append((t["a"], t["b"], "no control path through the mesh"))
                continue
            kept_ties.append(t)
            twin.add_tie(Tie(t["a"], t["b"], t["cap_mw"], t.get("kind", "AC"), t.get("km", 100.0)))
        router = EnergyRouter(twin)
        pkts = plan_packets_from_balances(router, pic.surplus, pic.deficit, now, duration_s, priority)
        out = []
        for p in pkts:
            self.seq += 1
            signer = self.mesh.nodes[p.source].ident if p.source in self.mesh.nodes else None
            h = header_for(p, self.reg, self.clock, self.seq, signer=signer)
            out.append((h, p))
        return {"picture": pic, "packets": out, "withheld": withheld, "router": router}
