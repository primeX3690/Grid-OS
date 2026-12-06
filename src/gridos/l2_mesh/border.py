"""Layer 2 — cross-border validation nodes and consensus gates.

Two boundary nodes (one per country, each with its own identity key and KEM key) sit on a border corridor.

1. ``handshake``      mutual authentication (each side signs both nonces and both identities) plus a KEM key agreement;
                      the resulting ``SecureChannel`` (AES-256-GCM) carries the meter readings.
2. ``settle_window``  each side signs its own meter reading for a metering window; the gate accepts the window only if
                      the two readings agree after the corridor loss (``tolerance_frac``); an accepted window becomes ONE
                      ledger transaction carrying BOTH signatures (neither country can later alter it alone).  A
                      disagreement writes a ``border_dispute`` entry and closes the gate: ``authorize`` refuses further
                      transfers until ``reconcile``.
3. ``authorize``      the power-switch permission: gate open, handshake fresh (``session_ttl_s``), requested MW within the
                      agreed corridor limit.

The crypto is real (Ed25519, ML-KEM/X25519 hybrid when available, AES-256-GCM); the trust model is two sovereign operators
with pre-exchanged public keys (``pin``), not a PKI.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

from .crypto import Identity, canonical, verify
from .dag import DagLedger, Tx
from .pqc import SecureChannel, default_kem


class BorderError(Exception):
    pass


@dataclass
class BoundaryNode:
    country: str
    ident: Identity
    kem: object = field(default_factory=default_kem)

    def __post_init__(self) -> None:
        self.kem_pk, self._kem_sk = self.kem.keygen()
        self.pinned: dict[str, bytes] = {}          # peer country -> pinned identity public key

    def pin(self, peer: "BoundaryNode") -> None:
        self.pinned[peer.country] = peer.ident.public

    def sign(self, msg: bytes) -> bytes:
        return self.ident.sign(msg)

    def decaps(self, ct) -> bytes:
        return self.kem.decaps(self._kem_sk, ct)


@dataclass
class Session:
    channel: SecureChannel
    established_s: float


@dataclass
class WindowResult:
    accepted: bool
    window: int
    reading_a_mwh: float
    reading_b_mwh: float
    expected_b_mwh: float
    tx_id: str | None
    reason: str = ""


class BorderGate:
    def __init__(self, a: BoundaryNode, b: BoundaryNode, ledger: DagLedger | None = None, limit_mw: float = 500.0,
                 loss_frac: float = 0.02, tolerance_frac: float = 0.005, session_ttl_s: float = 3600.0, seed: int = 1):
        self.a, self.b = a, b
        self.ledger = ledger or DagLedger()
        for n in (a, b):
            self.ledger.register(n.ident)
        self.limit_mw, self.loss_frac, self.tol, self.ttl = limit_mw, loss_frac, tolerance_frac, session_ttl_s
        self.session: Session | None = None
        self.open = True
        self.rng = random.Random(seed)
        self.records: list = []

    # ------------------------------------------------------------------ handshake
    def handshake(self, now: float = 0.0) -> Session:
        a, b = self.a, self.b
        if a.pinned.get(b.country) != b.ident.public or b.pinned.get(a.country) != a.ident.public:
            raise BorderError("peer identity key not pinned")
        na, nb = os.urandom(16), os.urandom(16)
        transcript = canonical([a.country, b.country, na.hex(), nb.hex()])
        sig_b = b.sign(b"B" + transcript)                      # B answers A's challenge
        if not verify(a.pinned[b.country], sig_b, b"B" + transcript):
            raise BorderError("B failed to prove identity")
        sig_a = a.sign(b"A" + transcript)                      # A answers B's challenge
        if not verify(b.pinned[a.country], sig_a, b"A" + transcript):
            raise BorderError("A failed to prove identity")
        ct, ss_a = a.kem.encaps(b.kem_pk)                      # A -> B key agreement
        ss_b = b.decaps(ct)
        if ss_a != ss_b:
            raise BorderError("key agreement mismatch")
        self.session = Session(SecureChannel(ss_a, "aes256gcm"), now)
        return self.session

    def _session_ok(self, now: float) -> bool:
        return self.session is not None and now - self.session.established_s <= self.ttl

    # ------------------------------------------------------------------ consensus gate
    def _record(self, window: int, reading_a: float, reading_b: float) -> dict:
        return {"a": self.a.country, "b": self.b.country, "window": window,
                "a_mwh": round(reading_a, 6), "b_mwh": round(reading_b, 6)}

    def settle_window(self, window: int, reading_a_mwh: float, reading_b_mwh: float, now: float = 0.0) -> WindowResult:
        if not self._session_ok(now):
            raise BorderError("no fresh authenticated session")
        rec = self._record(window, reading_a_mwh, reading_b_mwh)
        body = canonical(rec)
        # each side signs its own reading statement over the shared record; the readings travel over the AES-256-GCM channel
        blob_a = self.session.channel.seal(body, b"a->b")
        assert self.session.channel.open(blob_a, b"a->b") == body
        expected_b = reading_a_mwh * (1.0 - self.loss_frac)
        err = abs(reading_b_mwh - expected_b) / max(abs(expected_b), 1e-9)
        sig_a, sig_b = self.a.sign(body), self.b.sign(body)
        parents = self.ledger.select_parents(self.rng)
        if err <= self.tol:
            payload = {**rec, "sig_a": sig_a.hex(), "sig_b": sig_b.hex(), "loss_frac": self.loss_frac}
            tx = Tx.create(self.a.ident, parents, "border_settlement", payload, now)
            self.ledger.add(tx, live=False)
            self.records.append(tx.tx_id)
            return WindowResult(True, window, reading_a_mwh, reading_b_mwh, expected_b, tx.tx_id)
        payload = {**rec, "expected_b_mwh": round(expected_b, 6), "err_frac": round(err, 6)}
        tx = Tx.create(self.a.ident, parents, "border_dispute", payload, now)
        self.ledger.add(tx, live=False)
        self.open = False
        return WindowResult(False, window, reading_a_mwh, reading_b_mwh, expected_b, tx.tx_id,
                            f"meter disagreement {err:.2%} > {self.tol:.2%}")

    def verify_record(self, payload: dict) -> bool:
        """Anyone holding the two pinned public keys can check an accepted settlement record."""
        rec = {k: payload[k] for k in ("a", "b", "window", "a_mwh", "b_mwh")}
        body = canonical(rec)
        return (verify(self.a.ident.public, bytes.fromhex(payload["sig_a"]), body)
                and verify(self.b.ident.public, bytes.fromhex(payload["sig_b"]), body))

    def authorize(self, mw: float, now: float = 0.0) -> tuple[bool, str]:
        if not self.open:
            return False, "gate closed after a dispute"
        if not self._session_ok(now):
            return False, "no fresh authenticated session"
        if abs(mw) > self.limit_mw:
            return False, f"{abs(mw):.0f} MW exceeds corridor limit {self.limit_mw:.0f} MW"
        return True, "ok"

    def reconcile(self, window: int, agreed_a_mwh: float, agreed_b_mwh: float, now: float = 0.0) -> WindowResult:
        self.open = True
        r = self.settle_window(window, agreed_a_mwh, agreed_b_mwh, now)
        if not r.accepted:
            self.open = False
        return r
