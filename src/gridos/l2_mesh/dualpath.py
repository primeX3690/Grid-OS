"""Dual-path trust and settlement plane (V4 layer 2): authentication that never waits for the ledger.

FAST PATH (budget < 50 ms, measured in tests): a device proves its DID with a signed ephemeral X25519 handshake (credential checked against the DID registry), after which every
message carries an HMAC-SHA256 tag under the session key plus a strictly increasing counter (replay window) and is checked against the credential's scopes. Per message this is a hash,
not a signature: microseconds.

SLOW PATH (1–5 s windows): every authorised action is queued (non-blocking, bounded) and sealed into Merkle-batched settlement transactions on the DAG ledger at window boundaries.
The decision on the fast path is taken BEFORE and WITHOUT the slow path; a stalled or partitioned ledger delays audit/settlement, never control. Queue overflow is counted and reported,
not hidden, and never back-pressures the fast path.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from gridos.l2_mesh.batch import seal_batch
from gridos.l2_mesh.crypto import Identity, sha3, verify
from gridos.l2_mesh.dag import DagLedger, Tx
from gridos.l2_mesh.did_zkp import DidRegistry, did_of, verify_credential
from gridos.l2_mesh.replay import ReplayWindow

FAST_BUDGET_S = 0.050
SLOW_WINDOW_RANGE_S = (1.0, 5.0)


class FastPathDenied(Exception):
    pass


def _raw(pub: X25519PublicKey) -> bytes:
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def _kdf(shared: bytes, transcript: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"gridos-fastpath-v1" + hashlib.sha256(transcript).digest()).derive(shared)


@dataclass(frozen=True)
class ClientHello:
    did: str
    credential: dict
    eph: bytes
    nonce: bytes
    sig: bytes


@dataclass(frozen=True)
class ServerHello:
    eph: bytes
    sig: bytes


@dataclass(frozen=True)
class Message:
    counter: int
    action: str
    payload: bytes
    tag: bytes


def _mac(key: bytes, did: str, m_counter: int, action: str, payload: bytes) -> bytes:
    return hmac.new(key, b"|".join([did.encode(), str(m_counter).encode(), action.encode(), hashlib.sha256(payload).digest()]), hashlib.sha256).digest()


class DeviceClient:
    """Device side of the handshake and message sealing."""

    def __init__(self, ident: Identity, credential: dict, gateway_public: bytes) -> None:
        self.ident, self.credential, self.gw_pub = ident, credential, gateway_public
        self.did = did_of(ident.public)
        self._eph = X25519PrivateKey.generate()
        self._nonce = os.urandom(16)
        self.key: bytes | None = None
        self.counter = 0

    def hello(self) -> ClientHello:
        eph = _raw(self._eph.public_key())
        return ClientHello(self.did, self.credential, eph, self._nonce, self.ident.sign(b"gridos-fp-c" + eph + self._nonce))

    def finish(self, sh: ServerHello) -> None:
        eph_c = _raw(self._eph.public_key())
        if not verify(self.gw_pub, sh.sig, b"gridos-fp-s" + eph_c + sh.eph + self._nonce):
            raise FastPathDenied("gateway signature invalid")
        self.key = _kdf(self._eph.exchange(X25519PublicKey.from_public_bytes(sh.eph)), eph_c + sh.eph + self._nonce)

    def seal(self, action: str, payload: bytes) -> Message:
        if self.key is None:
            raise FastPathDenied("handshake not completed")
        self.counter += 1
        return Message(self.counter, action, payload, _mac(self.key, self.did, self.counter, action, payload))


@dataclass
class Session:
    did: str
    key: bytes
    scopes: frozenset[str]
    expires: float
    cred_id: str
    window: ReplayWindow


@dataclass(frozen=True)
class Authorised:
    did: str
    action: str
    payload: bytes
    counter: int
    latency_s: float


class FastPath:
    def __init__(self, gateway: Identity, registry: DidRegistry, session_ttl_s: float = 300.0, replay_window: int = 64) -> None:
        self.gw, self.registry, self.ttl, self.win = gateway, registry, session_ttl_s, replay_window
        self.sessions: dict[str, Session] = {}
        self.denied: dict[str, int] = {}

    def _deny(self, why: str) -> FastPathDenied:
        self.denied[why] = self.denied.get(why, 0) + 1
        return FastPathDenied(why)

    def accept(self, hello: ClientHello, now: float) -> ServerHello:
        doc = self.registry.resolve(hello.did)
        if doc is None:
            raise self._deny("unknown DID")
        if not verify(doc.public_ed25519, hello.sig, b"gridos-fp-c" + hello.eph + hello.nonce):
            raise self._deny("proof of key possession failed")
        ok, why = verify_credential(hello.credential, self.registry, now)
        if not ok:
            raise self._deny(f"credential: {why}")
        if hello.credential["subject"] != hello.did:
            raise self._deny("credential issued to a different subject")
        eph_s = X25519PrivateKey.generate()
        eph_s_raw = _raw(eph_s.public_key())
        try:
            shared = eph_s.exchange(X25519PublicKey.from_public_bytes(hello.eph))
        except ValueError as e:
            raise self._deny("bad ephemeral key") from e
        key = _kdf(shared, hello.eph + eph_s_raw + hello.nonce)
        scopes = frozenset(hello.credential["claims"].get("scopes", []))
        self.sessions[hello.did] = Session(hello.did, key, scopes, min(now + self.ttl, hello.credential["exp"]), hello.credential["id"], ReplayWindow(self.win))
        return ServerHello(eph_s_raw, self.gw.sign(b"gridos-fp-s" + hello.eph + eph_s_raw + hello.nonce))

    def verify(self, did: str, m: Message, now: float) -> Authorised:
        t0 = time.perf_counter()
        s = self.sessions.get(did)
        if s is None:
            raise self._deny("no session")
        if now > s.expires:
            del self.sessions[did]
            raise self._deny("session expired")
        if s.cred_id in self.registry.revoked:
            del self.sessions[did]
            raise self._deny("credential revoked")
        if not hmac.compare_digest(_mac(s.key, did, m.counter, m.action, m.payload), m.tag):
            raise self._deny("bad tag")
        if s.window.check(m.counter) != "ok":
            raise self._deny("replayed or stale counter")
        if m.action not in s.scopes:
            raise self._deny(f"action {m.action} outside credential scopes")
        s.window.accept(m.counter)
        return Authorised(did, m.action, m.payload, m.counter, time.perf_counter() - t0)


class SlowPath:
    """Settlement and audit: non-blocking submit, window-batched sealing into the DAG."""

    def __init__(self, ledger: DagLedger, gateway: Identity, window_s: float = 2.0, capacity: int = 100_000, rng_seed: int = 1) -> None:
        lo, hi = SLOW_WINDOW_RANGE_S
        if not lo <= window_s <= hi:
            raise ValueError(f"slow-path window must be {lo}–{hi} s")
        import random
        self.ledger, self.gw, self.window_s, self.capacity = ledger, gateway, window_s, capacity
        self.queue: deque[dict] = deque()
        self.overflow = 0
        self.seq = 0
        self.last_flush = 0.0
        self.rng = random.Random(rng_seed)
        self.settled: list[str] = []
        self._lock = threading.Lock()
        ledger.register(gateway)

    def submit(self, event: dict) -> bool:
        with self._lock:
            if len(self.queue) >= self.capacity:
                self.overflow += 1
                return False
            self.queue.append(event)
            return True

    def tick(self, now: float) -> list[str]:
        if now - self.last_flush < self.window_s:
            return []
        self.last_flush = now
        return self.flush(now)

    def flush(self, now: float) -> list[str]:
        with self._lock:
            events = list(self.queue)
            self.queue.clear()
        if not events:
            return []
        parents = tuple(sorted(self.ledger.select_parents(self.rng, 2)))
        bodies, metas = [], []
        for e in events:
            self.seq += 1
            body = Tx.body(self.gw.name, parents, "settlement", e, now, self.seq)
            bodies.append(body)
            metas.append((e, self.seq))
        sigs = seal_batch(self.gw, bodies)
        ids = []
        for (e, seq), body, sig in zip(metas, bodies, sigs):
            tx = Tx(sha3(body + self.gw.public), self.gw.name, parents, "settlement", e, now, sig, seq)
            self.ledger.add(tx, live=True, now=now)
            ids.append(tx.tx_id)
        self.settled += ids
        return ids


class DualPlane:
    """Fast decision first, settlement afterwards. `handle` never touches the ledger."""

    def __init__(self, fast: FastPath, slow: SlowPath) -> None:
        self.fast, self.slow = fast, slow
        self.latencies_s: list[float] = []

    def handle(self, did: str, m: Message, now: float) -> Authorised:
        t0 = time.perf_counter()
        a = self.fast.verify(did, m, now)
        self.slow.submit({"did": did, "action": a.action, "counter": a.counter, "digest": hashlib.sha256(m.payload).hexdigest(), "ts": now})
        self.latencies_s.append(time.perf_counter() - t0)
        return a

    def p99_s(self) -> float:
        d = sorted(self.latencies_s)
        return d[min(len(d) - 1, int(0.99 * len(d)))] if d else 0.0
