"""OT security building blocks (IEC 62443 SR 1.x/2.x/3.x/6.x, NERC CIP-005/007/010 style controls): mutual TLS, role-based command authorisation,
read-only vs closed-loop actuation modes with explicit arming and dual control, and a tamper-evident (hash-chained, HMAC-sealed) audit log.

This module provides the mechanisms; compliance with 62443/CIP is an organisational and certification matter that software alone cannot grant."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import ssl
import threading
import time
from dataclasses import dataclass, field

from ..l1_twin.pal import Command, CommandGate, CommandRejected
from ..l4_ai.control_envelope import ACTIONS, assess


# ------------------------------------------------------------------ mutual TLS
def server_context(cert: str, key: str, client_ca: str) -> ssl.SSLContext:
    c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    c.minimum_version = ssl.TLSVersion.TLSv1_2
    c.load_cert_chain(cert, key)
    c.load_verify_locations(client_ca)
    c.verify_mode = ssl.CERT_REQUIRED                        # mutual TLS: no client certificate, no session
    return c


def client_context(cert: str, key: str, server_ca: str) -> ssl.SSLContext:
    c = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    c.minimum_version = ssl.TLSVersion.TLSv1_2
    c.load_cert_chain(cert, key)
    c.load_verify_locations(server_ca)
    c.check_hostname = True
    c.verify_mode = ssl.CERT_REQUIRED
    return c


# ------------------------------------------------------------------ tamper-evident audit log
class AuditChain:
    """Append-only JSONL. entry_hash = SHA-256(prev_hash || canonical record); seal = HMAC-SHA256(key, entry_hash). Editing, deleting or reordering any
    line breaks every later hash; forging a replacement chain needs the HMAC key. Keep the key in the HSM/secret store and ship the head hash off-box periodically."""
    GENESIS = "0" * 64

    def __init__(self, path: str, key: bytes):
        if len(key) < 16:
            raise ValueError("audit HMAC key must be >= 16 bytes")
        self.path, self.key, self._lock = path, key, threading.Lock()
        self.head, self.n = self.GENESIS, 0
        if os.path.exists(path):
            ok, n, head = self._scan()
            if not ok:
                raise ValueError(f"audit log {path} is corrupt/tampered at entry {n}")
            self.head, self.n = head, n

    def _scan(self):
        prev, n = self.GENESIS, 0
        for line in open(self.path, "rb"):
            try:
                e = json.loads(line)
                body = json.dumps(e["rec"], sort_keys=True, separators=(",", ":")).encode()
                h = hashlib.sha256(prev.encode() + body).hexdigest()
                if e["prev"] != prev or e["hash"] != h or not hmac.compare_digest(e["seal"], hmac.new(self.key, h.encode(), "sha256").hexdigest()):
                    return False, n, prev
            except (KeyError, ValueError, TypeError):
                return False, n, prev
            prev, n = e["hash"], n + 1
        return True, n, prev

    def append(self, rec: dict) -> str:
        with self._lock:
            body = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()
            h = hashlib.sha256(self.head.encode() + body).hexdigest()
            e = {"rec": rec, "prev": self.head, "hash": h, "seal": hmac.new(self.key, h.encode(), "sha256").hexdigest()}
            with open(self.path, "ab") as f:
                f.write(json.dumps(e, sort_keys=True).encode() + b"\n")
                f.flush()
                os.fsync(f.fileno())
            self.head, self.n = h, self.n + 1
            return h

    def verify(self) -> tuple[bool, int]:
        ok, n, _ = self._scan()
        return ok, n


# ------------------------------------------------------------------ roles + actuation guard
ROLE_RANK = {"viewer": 0, "operator": 1, "engineer": 2, "admin": 3}
# command class -> minimum role. "protection_setting" can never be sent by the closed loop (engineer, dual control).
COMMAND_CLASSES = {"setpoint": "operator", "breaker": "operator", "tap_cap": "operator", "der_dispatch": "operator", "config": "engineer", "protection_setting": "engineer", "firmware": "admin"}
DUAL_CONTROL = frozenset({"protection_setting", "firmware", "breaker"})
# central-control actions per command class, assessed against the link's latency via control_envelope
ACTION_OF = {"setpoint": "agc_setpoint", "breaker": "cascade_load_shed_central", "tap_cap": "capacitor_bank_switch", "der_dispatch": "tariff_or_dr_signal"}


class AuthzError(Exception):
    pass


@dataclass
class ActuationGuard:
    """Gate every outbound command. Default mode is READ_ONLY. CLOSED_LOOP must be armed by an engineer+ for a bounded time; automatic (non-human) actors may only
    use CLOSED_LOOP while armed and only for classes in ``auto_classes``."""
    gate: CommandGate
    audit: AuditChain
    clock: callable = time.time
    link: str = "fibre_wan"
    auto_classes: frozenset = frozenset({"setpoint", "der_dispatch", "tap_cap"})
    mode: str = "READ_ONLY"
    armed_until: float = 0.0
    _pending: dict = field(default_factory=dict)

    def arm(self, who: str, role: str, seconds: float = 900.0) -> None:
        if ROLE_RANK.get(role, -1) < ROLE_RANK["engineer"]:
            self.audit.append({"t": self.clock(), "ev": "arm_denied", "who": who, "role": role})
            raise AuthzError("arming closed-loop actuation needs engineer or admin")
        self.mode, self.armed_until = "CLOSED_LOOP", self.clock() + min(seconds, 3600.0)
        self.audit.append({"t": self.clock(), "ev": "armed", "who": who, "role": role, "until": self.armed_until})

    def disarm(self, who: str) -> None:
        self.mode, self.armed_until = "READ_ONLY", 0.0
        self.audit.append({"t": self.clock(), "ev": "disarmed", "who": who})

    def authorise(self, who: str, role: str, cls: str, point: str, value, cosigner: tuple | None = None, automatic: bool = False) -> Command:
        now = self.clock()
        deny = lambda why: (self.audit.append({"t": now, "ev": "denied", "who": who, "role": role, "cls": cls, "point": point, "why": why}), (_ for _ in ()).throw(AuthzError(why)))
        if self.mode == "CLOSED_LOOP" and now >= self.armed_until:
            self.mode = "READ_ONLY"
        if cls not in COMMAND_CLASSES:
            deny("unknown command class")
        if ROLE_RANK.get(role, -1) < ROLE_RANK[COMMAND_CLASSES[cls]]:
            deny(f"role {role} may not issue {cls}")
        if self.mode != "CLOSED_LOOP":
            deny("actuation disarmed (read-only mode)")
        if automatic and cls not in self.auto_classes:
            deny(f"automatic actors may not issue {cls}")
        if cls in DUAL_CONTROL:
            c = cosigner
            if not c or c[0] == who or ROLE_RANK.get(c[1], -1) < ROLE_RANK[COMMAND_CLASSES[cls]]:
                deny("dual control: a second, different, sufficiently privileged person must co-sign")
        act = ACTION_OF.get(cls)
        if act and not assess(act, self.link).centralisable:
            deny(f"{act} cannot be met over {self.link}: use a local controller")
        try:
            cmd = self.gate.authorise(point, value, now)
        except CommandRejected as e:
            deny(str(e))
        self.audit.append({"t": now, "ev": "authorised", "who": who, "role": role, "cls": cls, "point": point, "value": value, "cosigner": cosigner[0] if cosigner else None})
        return cmd
