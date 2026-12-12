"""Zero-trust command gate: nothing reaches an actuator unless the command is signed, fresh, not replayed, inside the issuer's role, rate-limited
and (for high-impact actions) co-signed by a second, different issuer. Deny by default; every decision goes to a hash-chained log.

Envelope: {cmd:{kind,target,value,reason}, issuer, seq, ts, nonce} signed (Ed25519, canonical JSON) by the issuer's HSM key.
``GatedSink`` wraps any ``kinetic.CommandSink``: L4 signs with the node's HSM identity, the gate verifies, only then the sink is called.
"""
from __future__ import annotations
from gridos.config import OperationMode
from gridos.l1_twin.interlock import OperationBlocked, OperationInterlock

import hashlib
import json
import time
from dataclasses import dataclass

from gridos.l2_mesh.hsm import Hsm, verify
from gridos.l2_mesh.replay import ReplayWindow


def canonical(o) -> bytes:
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


@dataclass
class Role:
    name: str
    kinds: frozenset                       # allowed command kinds
    targets_prefix: tuple = ("",)          # allowed target prefixes
    max_value: float = float("inf")        # e.g. MW to shed
    rate_per_min: int = 30


@dataclass
class Issuer:
    name: str
    public: bytes
    role: Role
    revoked: bool = False


class TrustRegistry:
    def __init__(self) -> None:
        self.issuers: dict[str, Issuer] = {}

    def enrol(self, name: str, public: bytes, role: Role) -> None:
        self.issuers[name] = Issuer(name, public, role)

    def revoke(self, name: str) -> None:
        self.issuers[name].revoked = True


HIGH_IMPACT = {"OPEN_BREAKER", "ISOLATE_FEEDER"}


def sign_command(hsm: Hsm, label: str, issuer: str, seq: int, cmd: dict, ts: float | None = None, nonce: str = "") -> dict:
    env = {"cmd": cmd, "issuer": issuer, "seq": seq, "ts": time.time() if ts is None else ts, "nonce": nonce}
    return {**env, "sig": hsm.sign(label, canonical(env)).hex()}


class CommandGate:
    def __init__(self, registry: TrustRegistry, max_age_s: float = 5.0, two_person: set | None = None, clock=time.time, window: int = 256):
        self.reg, self.max_age, self.two = registry, max_age_s, HIGH_IMPACT if two_person is None else two_person
        self.clock = clock; self.windows: dict[str, ReplayWindow] = {}
        self.recent: dict[str, list[float]] = {}
        self.log: list[dict] = []; self._head = "0" * 64; self.window = window

    def _record(self, decision: str, why: str, env: dict | None) -> None:
        e = env if isinstance(env, dict) else {}
        c = e.get("cmd") if isinstance(e.get("cmd"), dict) else {}
        rec = {"t": self.clock(), "decision": decision, "why": why, "issuer": e.get("issuer") if isinstance(e.get("issuer"), (str, int)) else None,
               "seq": e.get("seq") if isinstance(e.get("seq"), (int, float)) else None, "kind": c.get("kind") if isinstance(c.get("kind"), str) else None, "prev": self._head}
        self._head = hashlib.sha3_256(canonical(rec)).hexdigest(); rec["hash"] = self._head
        self.log.append(rec)

    def verify_log(self) -> bool:
        h = "0" * 64
        for r in self.log:
            body = {k: v for k, v in r.items() if k != "hash"}
            if body["prev"] != h or hashlib.sha3_256(canonical(body)).hexdigest() != r["hash"]:
                return False
            h = r["hash"]
        return True

    def _check_one(self, env: dict, consume: bool) -> tuple[bool, str, Issuer | None]:
        try:
            iss = self.reg.issuers.get(env["issuer"])
            if iss is None:
                return False, "unknown issuer", None
            if iss.revoked:
                return False, "revoked issuer", iss
            body = {k: env[k] for k in ("cmd", "issuer", "seq", "ts", "nonce")}
            if not verify(iss.public, canonical(body), bytes.fromhex(env["sig"])):
                return False, "bad signature", iss
            now = self.clock()
            if abs(now - env["ts"]) > self.max_age:
                return False, "stale", iss
            cmd = env["cmd"]
            r = iss.role
            if cmd["kind"] not in r.kinds:
                return False, "role does not allow this command", iss
            if not any(str(cmd["target"]).startswith(p) for p in r.targets_prefix):
                return False, "target outside role scope", iss
            if abs(float(cmd.get("value", 0.0))) > r.max_value:
                return False, "value above role limit", iss
            w = self.windows.setdefault(iss.name, ReplayWindow(self.window))
            st = w.check(int(env["seq"]))
            if st != "ok":
                return False, f"replay window: {st}", iss
            rec = [t for t in self.recent.get(iss.name, []) if now - t < 60.0]
            if len(rec) >= r.rate_per_min:
                return False, "rate limit", iss
            if consume:
                rec.append(now); self.recent[iss.name] = rec
                w.accept(int(env["seq"]))
            return True, "ok", iss
        except (KeyError, ValueError, TypeError):
            return False, "malformed", None

    def authorise(self, env: dict, cosign: dict | None = None) -> bool:
        ok, why, iss = self._check_one(env, consume=False)
        if not ok:
            self._record("deny", why, env); return False
        cmd = env["cmd"]
        if cmd["kind"] in self.two:
            if cosign is None:
                self._record("deny", "second signature required", env); return False
            if cosign.get("cmd") != cmd or cosign.get("issuer") == env["issuer"]:
                self._record("deny", "co-signer must be a different issuer signing the same command", env); return False
            ok2, why2, _ = self._check_one(cosign, consume=False)
            if not ok2:
                self._record("deny", f"co-signature: {why2}", env); return False
            self._check_one(cosign, consume=True)
        self._check_one(env, consume=True)           # both signatures were fully checked above (rate limit included), so this only records them
        self._record("allow", "ok", env)
        return True


class GatedSink:
    """Wraps a kinetic CommandSink: every command is signed by this node's HSM key and must pass the gate before the real sink sees it."""

    def __init__(self, inner, gate: CommandGate, hsm: Hsm, label: str, issuer: str, cosigner=None, *,
                 operation_mode: OperationMode | None = None):
        self.inner, self.gate, self.hsm, self.label, self.issuer, self.cosigner = inner, gate, hsm, label, issuer, cosigner
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self.seq = 0; self.blocked = 0

    def authorise(self, cmd) -> bool:
        """Sign and validate a proposed command without releasing it."""
        self.seq += 1
        c = {"kind": cmd.kind, "target": cmd.target, "value": float(cmd.value), "reason": cmd.reason}
        env = sign_command(self.hsm, self.label, self.issuer, self.seq, c, ts=self.gate.clock())
        co = self.cosigner(c, self.gate.clock()) if self.cosigner else None
        return self.gate.authorise(env, co)

    def send(self, cmd) -> None:
        if self.authorise(cmd):
            try:
                self._interlock.check("field_sink", cmd.kind, cmd.target, cmd.value, ts=self.gate.clock())
                self.inner.send(cmd)
            except OperationBlocked:
                self.blocked += 1
        else:
            self.blocked += 1
