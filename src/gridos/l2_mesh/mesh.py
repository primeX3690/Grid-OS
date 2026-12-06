"""Layer 2 — decentralized mesh: gossip, peer discovery, jamming, quarantine.

Every node keeps its own replica of the DAG ledger and its own TrustManager.
Quarantine is decided locally on evidence and spreads by signed accusation
votes (quorum), so there is no central server to hack, jam or EMP.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import networkx as nx

from .crypto import Identity
from .dag import DagLedger, LedgerError, Tx
from .pki import PkiError, TrustStore
from .trust import TrustManager


@dataclass
class MeshNode:
    name: str
    ident: Identity
    ledger: DagLedger = field(default_factory=DagLedger)
    trust: TrustManager = field(default_factory=TrustManager)
    inbox: list = field(default_factory=list)
    seen: set = field(default_factory=set)
    votes: dict = field(default_factory=dict)
    alive: bool = True
    hostile: str | None = None      # None | "liar" | "forger"
    seq: int = 0
    cert: object = None             # PKI certificate (provisioned) and the CA chain that goes with it
    chain: list = field(default_factory=list)


class MeshNetwork:
    def __init__(self, seed: int = 7, quorum: int = 2, ledger_kwargs: dict | None = None, use_seq: bool = False, trust_store: TrustStore | None = None):
        self.g = nx.Graph()
        self.nodes: dict[str, MeshNode] = {}
        self.rng = random.Random(seed)
        self.quorum = quorum
        self.jam: dict[str, float] = {}
        self.stats = {"sent": 0, "dropped": 0, "rejected": 0, "cert_rejected": 0}
        self.ledger_kwargs, self.use_seq, self.trust_store = ledger_kwargs or {}, use_seq, trust_store
        self.reject_reasons: dict = {}

    # ---- topology ---------------------------------------------------------
    def add_node(self, name: str) -> MeshNode:
        n = MeshNode(name, Identity(name), ledger=DagLedger(**self.ledger_kwargs))
        self.nodes[name] = n
        self.g.add_node(name)
        return n

    def connect(self, a: str, b: str, loss: float = 0.02) -> None:
        self.g.add_edge(a, b, loss=loss)

    def provision(self, ca, chain: list | None = None, now: float = 0.0, only: list | None = None) -> None:
        """Issue every node (or `only`) a certificate from `ca`; `chain` = the CA certificates a verifier needs besides its trusted root."""
        for name, n in self.nodes.items():
            if only is None or name in only:
                n.cert, n.chain = ca.issue(name, n.ident.public, "node", now), list(chain or [])

    def discover(self, rounds: int | None = None, now: float = 0.0) -> None:
        """Peer discovery. Without a trust store: trust-on-first-use, hello messages carry bare public keys (v0.6 behaviour).
        With a trust store: hellos carry certificates, a key enters a ledger only if its chain verifies to a trusted root, is in its
        validity window and is not revoked."""
        rounds = rounds or nx.diameter(self.g)
        if self.trust_store is None:
            for n in self.nodes.values():
                n.ledger.register(n.ident)
            for _ in range(rounds):
                for a, b in self.g.edges:
                    na, nb = self.nodes[a], self.nodes[b]
                    na.ledger.keys.update(nb.ledger.keys)
                    nb.ledger.keys.update(na.ledger.keys)
            return
        known = {name: {} for name in self.nodes}                   # per node: subject -> (cert, chain) it has seen
        for name, n in self.nodes.items():
            if n.cert is not None:
                known[name][name] = (n.cert, n.chain)
        for _ in range(rounds):
            for a, b in self.g.edges:
                for x, y in ((a, b), (b, a)):
                    for subj, item in list(known[x].items()):
                        known[y].setdefault(subj, item)
        for name, n in self.nodes.items():
            for subj, (cert, chain) in known[name].items():
                try:
                    self.trust_store.verify(cert, chain, now)
                except PkiError:
                    self.stats["cert_rejected"] += 1
                    continue
                if cert.subject == subj:
                    n.ledger.register_key(subj, cert.public, now)

    def revoke(self, ca, serial: int, now: float = 0.0) -> None:
        """Publish a new CRL and apply it everywhere: the revoked node's key is dropped and the node is quarantined in every ledger."""
        crl = ca.revoke(serial)
        for n in self.nodes.values():
            if self.trust_store.apply_crl(crl, ca.cert):
                pass
            for nn, other in self.nodes.items():
                if other.cert is not None and other.cert.serial == serial and other.cert.issuer == ca.name:
                    n.ledger.keys.pop(nn, None)
                    n.ledger.quarantine(nn)

    def set_jamming(self, nodes: list[str], loss: float) -> None:
        for n in nodes:
            self.jam[n] = loss

    def kill(self, name: str) -> None:
        """EMP / hardware loss: node disappears; mesh must keep working."""
        self.nodes[name].alive = False

    # ---- messaging --------------------------------------------------------
    def _link_ok(self, a: str, b: str) -> bool:
        loss = self.g.edges[a, b]["loss"]
        loss = 1 - (1 - loss) * (1 - self.jam.get(a, 0)) * (1 - self.jam.get(b, 0))
        ok = self.rng.random() >= loss
        self.stats["sent"] += 1
        if not ok:
            self.stats["dropped"] += 1
        return ok

    def _broadcast(self, src: str, tx: Tx) -> None:
        for nb in self.g.neighbors(src):
            if self.nodes[nb].alive and self._link_ok(src, nb):
                self.nodes[nb].inbox.append(tx)

    def publish(self, name: str, kind: str, payload: dict, ts: float) -> Tx | None:
        n = self.nodes[name]
        if not n.alive:
            return None
        parents = n.ledger.select_parents(self.rng)
        if n.hostile == "forger":
            tx = Tx.create(Identity(name), parents, kind, payload, ts)  # wrong key, claims `name`
        else:
            n.seq += 1
            tx = Tx.create(n.ident, parents, kind, payload, ts, seq=n.seq if self.use_seq else 0)
            try:
                n.ledger.add(tx)
            except LedgerError:
                return None
        n.seen.add(tx.tx_id)
        self._broadcast(name, tx)
        return tx

    def _accuse(self, node: MeshNode, issuer: str, ts: float) -> None:
        if issuer in node.ledger.quarantined:
            return
        node.ledger.quarantine(issuer)
        self.publish(node.name, "trust", {"accuse": issuer}, ts)

    def tick(self, ts: float) -> None:
        for n in list(self.nodes.values()):
            if not n.alive:
                n.inbox.clear()
                continue
            inbox, n.inbox = n.inbox, []
            for tx in inbox:
                if tx.tx_id in n.seen:
                    continue
                n.seen.add(tx.tx_id)
                try:
                    attached = n.ledger.add(tx, now=ts)
                except LedgerError as e:
                    self.stats["rejected"] += 1
                    self.reject_reasons[str(e)] = self.reject_reasons.get(str(e), 0) + 1
                    if str(e) == "equivocation":
                        self._accuse(n, tx.issuer, ts)
                    if str(e) == "bad signature" and n.trust.report_invalid(tx.issuer):
                        self._accuse(n, tx.issuer, ts)
                    continue
                if tx.kind == "telemetry":
                    n.trust.observe(tx.issuer, tx.payload["key"], tx.payload["value"])
                elif tx.kind == "trust":
                    acc = tx.payload["accuse"]
                    n.votes.setdefault(acc, set()).add(tx.issuer)
                    if len(n.votes[acc]) >= self.quorum and acc != n.name:
                        n.ledger.quarantine(acc)
                if attached:
                    self._broadcast(n.name, tx)
            for bad in n.trust.evaluate():
                self._accuse(n, bad, ts)

    # ---- partition / recovery ---------------------------------------------
    def partition(self, group_a: list[str], group_b: list[str]) -> int:
        """Cut every link between the two groups (network split / jamming of a corridor)."""
        cut = [(a, b, dict(d)) for a, b, d in self.g.edges(data=True)
               if (a in group_a and b in group_b) or (a in group_b and b in group_a)]
        for a, b, _ in cut:
            self.g.remove_edge(a, b)
        self._cut = getattr(self, "_cut", []) + cut
        return len(cut)

    def heal(self) -> int:
        cut, self._cut = getattr(self, "_cut", []), []
        for a, b, d in cut:
            self.g.add_edge(a, b, **d)
        return len(cut)

    def anti_entropy(self, max_rounds: int = 20) -> int:
        """Pairwise ledger reconciliation across live links; returns txs transferred."""
        moved = 0
        for _ in range(max_rounds):
            progress = 0
            for a, b in self.g.edges:
                na, nb = self.nodes[a], self.nodes[b]
                if not (na.alive and nb.alive):
                    continue
                for src, dst in ((na, nb), (nb, na)):
                    missing = [t for tid, t in src.ledger.txs.items() if tid not in dst.ledger.txs]
                    for tx in sorted(missing, key=lambda t: t.ts):
                        try:
                            if dst.ledger.add(tx):
                                progress += 1
                            dst.seen.add(tx.tx_id)
                        except LedgerError:
                            pass
            moved += progress
            if not progress:
                break
        return moved

    def converged(self) -> bool:
        sets = [frozenset(n.ledger.txs) for n in self.nodes.values() if n.alive]
        return len(set(sets)) <= 1

    # ---- diagnostics ------------------------------------------------------
    def quarantined_by_majority(self, issuer: str) -> bool:
        live = [n for n in self.nodes.values() if n.alive and n.name != issuer]
        return sum(issuer in n.ledger.quarantined for n in live) > len(live) / 2

    def connectivity(self) -> float:
        live = [n for n, v in self.nodes.items() if v.alive]
        sub = self.g.subgraph(live)
        if not live:
            return 0.0
        return max(len(c) for c in nx.connected_components(sub)) / len(live)
