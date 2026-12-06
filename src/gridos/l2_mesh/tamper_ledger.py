"""Tamper events as write-once ledger records, and the gated remote-disconnect policy.

``TamperLedger`` signs each ``TamperEvent`` with the meter's identity and appends it to a ``DagLedger`` (kind "telemetry", payload type "tamper"). An
edited stored event fails signature validation on re-check (the existing ``tamper_detected`` test shape), and an employee without the meter's key
cannot forge a "no tamper" record: what cannot be promised is that nothing is ever deleted from ONE replica's disk; the promise is that every other
replica holds the signed record and the edit is detectable. ``DisconnectPolicy`` never disconnects on its own: it says whether a disconnect may be
REQUESTED, and the request must pass the zero-trust gate (role, two-person for a protected class).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from gridos.l1_twin.smart_meter import TamperEvent
from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.dag import DagLedger, Tx


class TamperLedger:
    def __init__(self, ledger: DagLedger | None = None, seed: int = 0):
        self.ledger = ledger or DagLedger()
        self.rng = random.Random(seed)
        self.meters: dict[str, Identity] = {}
        self.seq: dict[str, int] = {}
        self.ids: list[str] = []

    def enrol(self, ident: Identity) -> None:
        self.meters[ident.name] = ident
        self.ledger.register(ident)
        self.seq[ident.name] = 0

    def record(self, ev: TamperEvent) -> str:
        ident = self.meters[ev.meter]
        self.seq[ev.meter] += 1
        tx = Tx.create(ident, self.ledger.select_parents(self.rng), "telemetry", {"type": "tamper", "kind": ev.kind, "evidence": ev.evidence}, ev.t, self.seq[ev.meter])
        self.ledger.add(tx, live=False)
        self.ids.append(tx.tx_id)
        return tx.tx_id

    def events_of(self, meter: str) -> list[Tx]:
        return [t for t in self.ledger.txs.values() if t.issuer == meter and t.payload.get("type") == "tamper"]

    def verify_all(self) -> list[str]:
        """Re-validate every stored tamper record; returns the ids whose stored content no longer matches its signature."""
        bad = []
        for tid in self.ids:
            tx = self.ledger.txs.get(tid)
            if tx is None:
                bad.append(tid); continue
            body = Tx.body(tx.issuer, tx.parents, tx.kind, tx.payload, tx.ts, tx.seq)
            if not self.ledger._check_sig(tx, body):          # tx_id is the hash of the body and the key, so an edited payload no longer matches
                bad.append(tid)
        return bad


@dataclass
class DisconnectPolicy:
    protected: set = field(default_factory=set)        # hospitals, water pumps, defence ...
    min_events: int = 2
    window_s: float = 3600.0

    def may_request(self, meter: str, class_of: str, events: list[TamperEvent], now: float) -> tuple[bool, str]:
        if meter in self.protected or class_of in {"hospital", "water", "defence", "life-support"}:
            return False, "protected consumer: inspection only"
        recent = [e for e in events if now - e.t <= self.window_s and e.kind in {"bypass", "magnet", "cover_open"}]
        kinds = {e.kind for e in recent}
        if len(recent) >= self.min_events and len(kinds) >= 2:
            return True, "two independent tamper indicators; request needs the gate's two-person approval"
        return False, "not enough independent evidence: dispatch an inspection"
