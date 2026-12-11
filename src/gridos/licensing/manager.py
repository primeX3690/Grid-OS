"""Licence token issue/verify, the process-wide LicenseManager, the FastAPI gate and a worker registry.

Token: ``GOSL1.<b64url(JSON claims)>.<b64url(Ed25519 signature)>``. The vendor keeps the private key OFFLINE (``gridos license keygen``);
only the 32-byte PUBLIC key is deployed (``GRIDOS_LICENSE_PUBKEY`` hex/base64, or ``GRIDOS_LICENSE_PUBKEY_FILE``). Verification runs in the
Rust core when built (Ed25519 via ed25519-dalek) and falls back to ``cryptography`` otherwise - same token, same result.

Honest limits: a licence check inside software the customer controls can be removed by someone who can modify and rebuild the code.
It stops casual enablement of locked modules and gives a signed, expiring, auditable entitlement; for hard enforcement pair it with
hardware-bound tokens (``hw`` claim vs a TPM/HSM id), signed binaries and contractual terms.

Modes: ``enforced`` (a valid token is required; no token -> core only) and ``sandbox`` (evaluation: everything on, flagged in /api/license).
Default: sandbox ONLY if no token is configured, ``GRIDOS_ENV`` is not ``production`` and ``GRIDOS_LICENSE_MODE`` is not ``enforced``.
"""
from __future__ import annotations

import base64
import base64 as _b64
import json
import os
import threading
import time
from dataclasses import dataclass, field

from ..native_bridge import license_verify
from .editions import ALL_MODULES, CORE, EDITIONS, modules_for, module_for_path


class LicenseScopeError(Exception):
    """Raised when a request or worker needs a module the active licence does not include."""

    def __init__(self, module: str, edition: str, reason: str = "module not licensed"):
        super().__init__(f"{reason}: {module} (edition {edition})")
        self.module, self.edition, self.reason = module, edition, reason


def _enc(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def keygen() -> tuple[bytes, bytes]:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    k = Ed25519PrivateKey.generate()
    return (k.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()),
            k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw))


def issue(private_key: bytes, customer: str, edition: str, valid_days: float, *, extra_modules=(), removed_modules=(), tenant: str = "",
          hw: str = "", max_nodes: int = 0, now: float | None = None, jti: str = "") -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    modules_for(edition, extra_modules, removed_modules)               # validates names
    t = int(time.time() if now is None else now)
    claims = {"v": 1, "customer": customer, "tenant": tenant or customer, "edition": edition, "extra": sorted(extra_modules),
              "removed": sorted(removed_modules), "nbf": t, "exp": int(t + valid_days * 86400), "hw": hw, "max_nodes": int(max_nodes), "jti": jti or _enc(os.urandom(6))}
    payload = json.dumps(claims, sort_keys=True, separators=(",", ":")).encode()
    sig = Ed25519PrivateKey.from_private_bytes(bytes(private_key)).sign(payload)
    return f"GOSL1.{_enc(payload)}.{_enc(sig)}"


def parse_public_key(s: str) -> bytes:
    s = s.strip()
    try:
        b = bytes.fromhex(s)
        if len(b) == 32:
            return b
    except ValueError:
        pass
    b = _b64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
    if len(b) != 32:
        raise ValueError("public key must be 32 bytes (hex or base64)")
    return b


@dataclass
class State:
    mode: str                          # enforced | sandbox
    edition: str
    modules: frozenset
    customer: str = ""
    tenant: str = ""
    exp: int = 0
    error: str = ""
    max_nodes: int = 0
    revoked: bool = False


class LicenseManager:
    def __init__(self, token: str | None = None, public_key: bytes | None = None, mode: str | None = None, clock=time.time,
                 hw_id: str = "", revoked_jti: frozenset = frozenset()):
        self.clock, self.hw_id, self.revoked_jti = clock, hw_id, revoked_jti
        self._lock = threading.Lock()
        self._claims: dict | None = None
        self._err = ""
        self.public_key = public_key
        self.token = token
        env_mode = (mode or os.environ.get("GRIDOS_LICENSE_MODE", "")).lower()
        production = os.environ.get("GRIDOS_ENV", "").lower() == "production"
        if env_mode in ("enforced", "sandbox"):
            self.mode = env_mode
        else:
            self.mode = "enforced" if (token or production) else "sandbox"
        self.load(token)

    @classmethod
    def from_env(cls, **kw) -> "LicenseManager":
        tok = os.environ.get("GRIDOS_LICENSE_TOKEN")
        if not tok and os.environ.get("GRIDOS_LICENSE_FILE"):
            try:
                tok = open(os.environ["GRIDOS_LICENSE_FILE"]).read().strip()
            except OSError:
                tok = None
        pk = None
        raw = os.environ.get("GRIDOS_LICENSE_PUBKEY")
        if not raw and os.environ.get("GRIDOS_LICENSE_PUBKEY_FILE"):
            try:
                raw = open(os.environ["GRIDOS_LICENSE_PUBKEY_FILE"]).read()
            except OSError:
                raw = None
        if raw:
            pk = parse_public_key(raw)
        return cls(tok, pk, **kw)

    def load(self, token: str | None) -> None:
        with self._lock:
            self.token, self._claims, self._err = token, None, ""
            if not token:
                self._err = "no licence token"
                return
            if self.public_key is None:
                self._err = "no vendor public key configured"
                return
            try:
                c = license_verify(token, self.public_key, int(self.clock()))
                modules_for(c["edition"], c.get("extra", ()), c.get("removed", ()))
                if c.get("hw") and self.hw_id and c["hw"] != self.hw_id:
                    raise ValueError("licence is bound to different hardware")
                if c.get("jti") in self.revoked_jti:
                    raise ValueError("licence revoked")
                self._claims = c
            except (ValueError, KeyError, TypeError) as e:
                self._err = str(e)

    def state(self) -> State:
        """Re-verified on every call so expiry takes effect without a restart."""
        if self._claims is not None and int(self.clock()) >= int(self._claims["exp"]):
            self.load(self.token)
        c = self._claims
        if c is not None:
            return State("enforced" if self.mode == "enforced" else "sandbox", c["edition"], modules_for(c["edition"], c.get("extra", ()), c.get("removed", ())),
                         c["customer"], c.get("tenant", ""), int(c["exp"]), "", int(c.get("max_nodes", 0)))
        if self.mode == "sandbox":
            return State("sandbox", "ENTERPRISE_FULL", frozenset(ALL_MODULES), "sandbox-evaluation", "", 0, self._err)
        return State("enforced", "UNLICENSED", frozenset(), "", "", 0, self._err)

    def allows(self, module: str) -> bool:
        return module == CORE or module in self.state().modules

    def require(self, module: str) -> None:
        s = self.state()
        if module != CORE and module not in s.modules:
            raise LicenseScopeError(module, s.edition, s.error or "module not licensed")

    def describe(self) -> dict:
        s = self.state()
        return {"mode": s.mode, "edition": s.edition, "customer": s.customer, "expires": s.exp, "error": s.error, "max_nodes": s.max_nodes,
                "modules": sorted(s.modules), "locked": sorted(set(ALL_MODULES) - set(s.modules)), "core": True}


class WorkerRegistry:
    """Background workers per module. A worker whose module is not licensed is NEVER constructed or started (zero CPU/RAM); if the licence
    changes, ``reconcile`` starts newly licensed ones and stops (and drops) the ones that are no longer licensed."""

    def __init__(self, mgr: LicenseManager):
        self.mgr = mgr
        self._factories: dict[str, tuple] = {}
        self.running: dict[str, object] = {}

    def register(self, module: str, factory, stopper=lambda w: w.stop()):
        self._factories[module] = (factory, stopper)

    def reconcile(self) -> dict:
        started, stopped = [], []
        for module, (factory, stopper) in self._factories.items():
            ok = self.mgr.allows(module)
            if ok and module not in self.running:
                w = factory()
                self.running[module] = w
                started.append(module)
            elif not ok and module in self.running:
                stopper(self.running.pop(module))
                stopped.append(module)
        return {"started": started, "stopped": stopped}

    def stop_all(self):
        for module in list(self.running):
            self._factories[module][1](self.running.pop(module))
