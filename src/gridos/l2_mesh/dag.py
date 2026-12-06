"""Layer 2 — signed DAG ledger (tangle-style, no single point of failure).

v0.7 additions (all opt-in, v0.6 behaviour unchanged by default):
  * replay protection: per-issuer sequence numbers (`Tx.seq`) checked by a sliding window on live ingress, plus equivocation detection
    (two different transactions with the same issuer and sequence number = signed evidence of a double-sign) and an optional timestamp skew bound;
  * pruning + signed snapshots: transactions that are ancestors of *every* tip and older than a cut are dropped, a quorum-signed snapshot
    carries what a new node needs (frontier, keys, quarantine list, sequence high-water marks, a hash commitment to what was pruned);
  * batched signatures: a transaction whose signature field is a Merkle-batch proof is verified with one signature check per batch (batch.py);
  * bounded orphan pool.
"""
from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass, field

from .crypto import Identity, canonical, sha3, verify
from .replay import ReplayWindow

BATCH_MAGIC = b"BATCH1"


@dataclass(frozen=True)
class Tx:
    tx_id: str
    issuer: str
    parents: tuple[str, ...]
    kind: str                      # telemetry | packet | carbon | trust | control
    payload: dict
    ts: float
    sig: bytes
    seq: int = 0                   # 0 = unsequenced (v0.6); >= 1 enables replay/equivocation checks

    @staticmethod
    def body(issuer, parents, kind, payload, ts, seq: int = 0) -> bytes:
        d = {"i": issuer, "p": list(parents), "k": kind, "d": payload, "t": ts}
        if seq:
            d["q"] = seq
        return canonical(d)

    @classmethod
    def create(cls, ident: Identity, parents, kind: str, payload: dict, ts: float, seq: int = 0) -> "Tx":
        parents = tuple(sorted(parents))
        body = cls.body(ident.name, parents, kind, payload, ts, seq)
        return cls(sha3(body + ident.public), ident.name, parents, kind, payload, ts, ident.sign(body), seq)


class LedgerError(Exception):
    pass


@dataclass
class Snapshot:
    epoch: int
    cut_ts: float
    pruned_count: int
    pruned_root: str
    frontier: list                 # [(tx_id, ts)] pruned transactions that live transactions still reference
    seq_high: dict
    keys: dict                     # name -> public key (hex)
    quarantined: list
    signatures: list = field(default_factory=list)      # [(signer, sig)]

    def body(self) -> bytes:
        return canonical({"e": self.epoch, "c": self.cut_ts, "n": self.pruned_count, "r": self.pruned_root, "f": [list(x) for x in self.frontier],
                          "s": self.seq_high, "k": self.keys, "q": self.quarantined})


class DagLedger:
    GENESIS = "genesis"

    def __init__(self, replay_window: int | None = None, max_skew_s: float | None = None, orphan_cap: int = 2048,
                 auto_quarantine_equivocation: bool = False) -> None:
        self.txs: dict[str, Tx] = {}
        self.children: dict[str, set[str]] = {self.GENESIS: set()}
        self.keys: dict[str, bytes] = {}
        self.key_history: dict[str, list] = {}               # name -> [(public, not_before, not_after)] for rolled-over keys
        self.quarantined: set[str] = set()
        self._tips: set[str] = {self.GENESIS}
        self._orphans: dict[str, list[Tx]] = {}
        self._orphan_n = 0
        self.orphan_cap = orphan_cap
        self.replay_window, self.max_skew_s = replay_window, max_skew_s
        self.windows: dict[str, ReplayWindow] = {}
        self.seq_index: OrderedDict = OrderedDict()           # (issuer, seq) -> tx_id, bounded
        self.evidence: list = []
        self.auto_q = auto_quarantine_equivocation
        self.stubs: dict[str, float] = {}                     # pruned-but-referenced ids (frontier) -> ts
        self.pruned_count, self.pruned_root, self.epoch = 0, sha3(b"genesis"), 0
        self._sig_cache: set = set()                          # batch roots whose signature already verified
        self.stats = {"sigs_verified": 0, "batch_proofs_checked": 0}

    # ---- keys -------------------------------------------------------------------------------------------------------
    def register(self, ident: Identity) -> None:
        self.keys[ident.name] = ident.public

    def register_key(self, name: str, public: bytes, not_before: float = 0.0) -> None:
        old = self.keys.get(name)
        if old is not None and old != public:
            self.key_history.setdefault(name, []).append((old, 0.0, not_before))
        self.keys[name] = public

    def _candidate_keys(self, issuer: str, ts: float) -> list[bytes]:
        cur = self.keys.get(issuer)
        out = [cur] if cur is not None else []
        out += [k for k, nb, na in self.key_history.get(issuer, []) if nb <= ts < na or na == 0.0]
        return out

    def tips(self) -> list[str]:
        return sorted(self._tips)

    def select_parents(self, rng: random.Random, k: int = 2) -> list[str]:
        tips = self.tips()
        return rng.sample(tips, min(k, len(tips))) if tips else [self.GENESIS]

    # ---- validation -------------------------------------------------------------------------------------------------
    def _check_sig(self, tx: Tx, body: bytes) -> bool:
        for pub in self._candidate_keys(tx.issuer, tx.ts):
            if sha3(body + pub) != tx.tx_id:
                continue
            if tx.sig[:6] == BATCH_MAGIC:
                from .batch import verify_batch_sig
                ok, fresh = verify_batch_sig(pub, tx.sig, body, self._sig_cache)
                self.stats["batch_proofs_checked"] += 1
                self.stats["sigs_verified"] += int(fresh)
                if ok:
                    return True
            else:
                self.stats["sigs_verified"] += 1
                if verify(pub, tx.sig, body):
                    return True
        return False

    def validate(self, tx: Tx, live: bool = True, now: float | None = None) -> None:
        if tx.tx_id in self.txs or tx.tx_id in self.stubs:
            raise LedgerError("duplicate")
        if tx.issuer in self.quarantined:
            raise LedgerError("issuer quarantined")
        if not self._candidate_keys(tx.issuer, tx.ts):
            raise LedgerError("unknown issuer")
        body = Tx.body(tx.issuer, tx.parents, tx.kind, tx.payload, tx.ts, tx.seq)
        if not self._check_sig(tx, body):
            raise LedgerError("bad signature")
        if self.max_skew_s is not None and now is not None and abs(tx.ts - now) > self.max_skew_s:
            raise LedgerError("timestamp outside the allowed skew")
        if tx.seq:
            prev = self.seq_index.get((tx.issuer, tx.seq))
            if prev is not None and prev != tx.tx_id:
                self.evidence.append({"issuer": tx.issuer, "seq": tx.seq, "tx_ids": (prev, tx.tx_id)})
                if self.auto_q:
                    self.quarantined.add(tx.issuer)
                raise LedgerError("equivocation")
            if self.replay_window and live:
                w = self.windows.get(tx.issuer)
                if w is not None:
                    verdict = w.check(tx.seq)
                    if verdict != "ok":
                        raise LedgerError(verdict)                # "replay" | "stale" | "invalid"

    def _known(self, p: str) -> bool:
        return p == self.GENESIS or p in self.txs or p in self.stubs

    def add(self, tx: Tx, live: bool = True, now: float | None = None) -> bool:
        """Returns True if attached, False if parked as orphan (missing parents). live=False (bulk/anti-entropy sync) skips the replay window
        but keeps duplicate and equivocation checks."""
        self.validate(tx, live, now)
        missing = [p for p in tx.parents if not self._known(p)]
        if missing:
            if self._orphan_n >= self.orphan_cap:                 # bounded memory: drop the oldest parked transaction
                k = next(iter(self._orphans))
                self._orphans[k].pop(0); self._orphan_n -= 1
                if not self._orphans[k]:
                    del self._orphans[k]
            self._orphans.setdefault(missing[0], []).append(tx)
            self._orphan_n += 1
            return False
        self.txs[tx.tx_id] = tx
        self.children[tx.tx_id] = set()
        for p in tx.parents:
            self.children[p].add(tx.tx_id)
            self._tips.discard(p)
        self._tips.add(tx.tx_id)
        if tx.seq:
            if self.replay_window:
                self.windows.setdefault(tx.issuer, ReplayWindow(self.replay_window)).accept(tx.seq)
            self.seq_index[(tx.issuer, tx.seq)] = tx.tx_id
            while len(self.seq_index) > 16 * (self.replay_window or 1024):
                self.seq_index.popitem(last=False)
        for orphan in self._orphans.pop(tx.tx_id, []):
            self._orphan_n -= 1
            try:
                self.add(orphan, live, now)
            except LedgerError:
                pass
        return True

    # ---- weights ----------------------------------------------------------------------------------------------------
    def cumulative_weight(self, tx_id: str) -> int:
        seen, stack = set(), [tx_id]
        while stack:
            cur = stack.pop()
            for c in self.children.get(cur, ()):
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return len(seen) + 1

    def confirmed(self, tx_id: str, threshold: int = 5) -> bool:
        return self.cumulative_weight(tx_id) >= threshold

    def quarantine(self, issuer: str) -> None:
        self.quarantined.add(issuer)

    def acyclic(self) -> bool:
        order = {self.GENESIS: 0, **{s: 0 for s in self.stubs}}
        for tx in sorted(self.txs.values(), key=lambda t: t.ts):
            if any(p not in order for p in tx.parents):
                return False
            order[tx.tx_id] = max(order[p] for p in tx.parents) + 1
        return True

    # ---- pruning and snapshots --------------------------------------------------------------------------------------
    def _ancestors(self, tx_id: str) -> set:
        seen, stack = set(), list(self.txs[tx_id].parents) if tx_id in self.txs else []
        while stack:
            p = stack.pop()
            if p in seen or p == self.GENESIS or p not in self.txs:
                continue
            seen.add(p)
            stack.extend(self.txs[p].parents)
        return seen

    def prune(self, cut_ts: float) -> dict:
        """Drop every transaction older than cut_ts that is an ancestor of *all* current tips (so it is referenced, directly or
        indirectly, by anything that can still be built on). Ancestor-closed by construction. Frontier members stay as id stubs so
        late transactions may still name them as parents."""
        tips = [t for t in self._tips if t in self.txs]
        if not tips:
            return {"pruned": 0}
        common = None
        for t in tips:
            a = self._ancestors(t)
            common = a if common is None else common & a
        P = {x for x in (common or set()) if self.txs[x].ts < cut_ts}
        if not P:
            return {"pruned": 0}
        frontier = {p for p in P if any(c not in P for c in self.children.get(p, ()))}
        ids = sorted(P)
        self.pruned_root = sha3((self.pruned_root + "".join(sha3(i.encode()) for i in ids)).encode())
        self.pruned_count += len(P)
        for p in P:
            tx = self.txs.pop(p)
            if p in frontier:
                self.stubs[p] = tx.ts
            else:
                self.children.pop(p, None)
        for p in list(frontier):
            self.children.setdefault(p, set())
            self.children[p] = {c for c in self.children[p] if c not in P}
        for st_id in [x for x in self.stubs if x not in frontier]:        # an old stub whose live children have all been pruned too is no longer needed
            self.children[st_id] = {c for c in self.children.get(st_id, ()) if c not in P}
            if not self.children[st_id]:
                del self.stubs[st_id]; self.children.pop(st_id, None)
        self.epoch += 1
        return {"pruned": len(P), "frontier": len(frontier), "live": len(self.txs)}

    def make_snapshot(self, committee: list[Identity]) -> Snapshot:
        hi = {}
        for (iss, seq) in self.seq_index:
            hi[iss] = max(hi.get(iss, 0), seq)
        for iss, w in self.windows.items():
            hi[iss] = max(hi.get(iss, 0), w.highest)
        snap = Snapshot(self.epoch, max(self.stubs.values(), default=0.0), self.pruned_count, self.pruned_root,
                        sorted(self.stubs.items()), hi, {n: k.hex() for n, k in self.keys.items()}, sorted(self.quarantined))
        body = snap.body()
        snap.signatures = [(i.name, i.sign(body)) for i in committee]
        return snap

    @classmethod
    def from_snapshot(cls, snap: Snapshot, committee: dict[str, bytes], quorum: int, **kw) -> "DagLedger":
        body = snap.body()
        good = {n for n, s in snap.signatures if n in committee and verify(committee[n], s, body)}
        if len(good) < quorum:
            raise LedgerError(f"snapshot has {len(good)} valid committee signatures, {quorum} required")
        led = cls(**kw)
        led.keys = {n: bytes.fromhex(k) for n, k in snap.keys.items()}
        led.quarantined = set(snap.quarantined)
        led.stubs = {i: t for i, t in snap.frontier}
        for i in led.stubs:
            led.children[i] = set()
        led._tips = set(led.stubs) or {cls.GENESIS}
        led.pruned_count, led.pruned_root, led.epoch = snap.pruned_count, snap.pruned_root, snap.epoch
        if led.replay_window:
            for iss, hi in snap.seq_high.items():
                w = led.windows.setdefault(iss, ReplayWindow(led.replay_window))
                w.highest = hi
                w.bitmap = (1 << min(led.replay_window, hi)) - 1 if hi else 0        # conservative: everything up to the mark counts as seen
        return led
