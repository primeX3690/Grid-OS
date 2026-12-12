"""Authentication and roles for the v2 API — standard library only (PBKDF2-HMAC-SHA256 password hashes, HS256 bearer tokens).

Roles: viewer (read + watch live streams) < operator (run/validate scenarios, inject events into a live run) < admin (manage users).
Configuration: GRIDOS_SECRET (token signing key; a random per-process key is used if unset, so tokens do not survive a restart),
GRIDOS_USERS (path of a JSON user file, mode 0600), GRIDOS_ADMIN_PASSWORD (creates user 'admin' at first start if the store is empty),
GRIDOS_PBKDF2_ITERS (default 200000), GRIDOS_TOKEN_TTL_S (default 3600).
Not included: TLS termination (put the API behind a TLS proxy), MFA, SSO/OIDC, token revocation lists (tokens are short-lived), password reset flow,
per-IP rate limiting beyond the lock-out below.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path

ROLES = {"viewer": 1, "operator": 2, "admin": 3}


class EditionAccess:
    """Intersect a deployment profile with signed licence entitlements."""

    def __init__(self, manager, configured_edition: str | None = None):
        from gridos.regionconf import EDITION_PROFILES
        if configured_edition is not None and configured_edition not in EDITION_PROFILES:
            raise ValueError(f"unknown deployment edition {configured_edition!r}")
        self.manager = manager
        self.configured_edition = configured_edition

    def scope(self, state):
        from gridos.regionconf import EDITION_PROFILES
        # A sandbox deployment can preview an edition. A signed edition always keeps its own boundaries.
        signed_profile = EDITION_PROFILES.get(state.edition)
        deployment = EDITION_PROFILES.get(self.configured_edition)
        restricted_profiles = [p for p in (signed_profile, deployment) if p and not p.full_workbench]
        modules = set(state.modules)
        for profile in restricted_profiles:
            modules.intersection_update(profile.workflows)
        full_workbench = not restricted_profiles and state.edition != "UNLICENSED"
        name = state.edition
        if deployment and (not signed_profile or signed_profile.full_workbench) and state.edition != "UNLICENSED":
            name = deployment.name if not deployment.full_workbench else state.edition
        return name, modules, full_workbench

    def describe(self) -> dict:
        from gridos.licensing.editions import ALL_MODULES
        state = self.manager.state()
        name, modules, full = self.scope(state)
        return {"edition": name, "full_workbench": full, "modules": sorted(modules),
                "locked": sorted(set(ALL_MODULES) - modules)}

    def allows_generator_kind(self, kind: str) -> bool:
        state = self.manager.state()
        return ("SOLAR_WIND_IPP" not in (state.edition, self.configured_edition)
                or kind.upper() in ("SOLAR", "WIND", "BESS"))

    def allows_module(self, module: str) -> bool:
        return module in self.scope(self.manager.state())[1]

    def require(self, path: str) -> None:
        from gridos.licensing.editions import CORE, module_for_path
        from gridos.licensing.manager import LicenseScopeError
        state = self.manager.state()
        edition, modules, full = self.scope(state)
        module = module_for_path(path)
        bootstrap = {"/", "/health", "/api/license", "/api/v2/login", "/api/v2/me"}
        route = path.rstrip("/") or "/"
        account = route == "/api/v2/users" or route.startswith("/api/v2/users/")
        dashboard = route == "/ui" or route.startswith("/ui/")
        if module != CORE:
            if module not in modules:
                raise LicenseScopeError(module, edition)
        elif not full and route not in bootstrap and not account and not dashboard:
            raise LicenseScopeError("enterprise_workbench", edition)


def secret_env(name: str, default: str = "") -> str:
    """Value of $NAME, or the contents of the file named by $NAME_FILE (Docker/Kubernetes secrets); the file wins, trailing newline stripped."""
    f = os.environ.get(name + "_FILE")
    if f:
        with open(f) as fh:
            return fh.read().strip()
    return os.environ.get(name, default)


class AuthError(Exception):
    pass


def hash_password(password: str, iters: int | None = None, salt: bytes | None = None) -> str:
    iters = iters or int(os.environ.get("GRIDOS_PBKDF2_ITERS", "200000"))
    salt = salt or secrets.token_bytes(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iters)
    return f"pbkdf2_sha256${iters}${salt.hex()}${h.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt, h = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        calc = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(iters))
        return hmac.compare_digest(calc, bytes.fromhex(h))
    except (ValueError, TypeError):
        return False


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


class TokenService:
    def __init__(self, secret: str | bytes | None = None, ttl_s: int | None = None, clock=time.time):
        self.secret = (secret.encode() if isinstance(secret, str) else secret) or secret_env("GRIDOS_SECRET").encode() or secrets.token_bytes(32)
        self.ttl = ttl_s or int(os.environ.get("GRIDOS_TOKEN_TTL_S", "3600"))
        self.clock = clock

    def issue(self, sub: str, role: str) -> tuple[str, int]:
        exp = int(self.clock()) + self.ttl
        head, body = _b64(b'{"alg":"HS256","typ":"JWT"}'), _b64(json.dumps({"sub": sub, "role": role, "exp": exp}, separators=(",", ":")).encode())
        sig = _b64(hmac.new(self.secret, f"{head}.{body}".encode(), hashlib.sha256).digest())
        return f"{head}.{body}.{sig}", exp

    def verify(self, token: str) -> dict:
        try:
            head, body, sig = token.split(".")
            if json.loads(_unb64(head)).get("alg") != "HS256":
                raise AuthError("unsupported algorithm")                        # never accept 'none' or a downgraded algorithm
            good = _b64(hmac.new(self.secret, f"{head}.{body}".encode(), hashlib.sha256).digest())
            if not hmac.compare_digest(good, sig):
                raise AuthError("bad signature")
            claims = json.loads(_unb64(body))
        except AuthError:
            raise
        except Exception as e:
            raise AuthError("malformed token") from e
        if claims.get("exp", 0) < self.clock():
            raise AuthError("token expired")
        if claims.get("role") not in ROLES:
            raise AuthError("unknown role")
        return claims


class UserStore:
    def __init__(self, path: str | None = None, iters: int | None = None):
        self.path = Path(path) if path else None
        self.iters = iters
        self.users: dict[str, dict] = {}
        self.lock = threading.Lock()
        if self.path and self.path.exists():
            self.users = json.loads(self.path.read_text())

    def _save(self) -> None:
        if self.path:
            self.path.write_text(json.dumps(self.users, indent=1))
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass

    def add(self, name: str, password: str, role: str) -> None:
        if role not in ROLES:
            raise AuthError(f"role must be one of {list(ROLES)}")
        if not name or len(name) > 64 or not name.replace("-", "").replace("_", "").replace(".", "").isalnum():
            raise AuthError("invalid user name")
        if len(password) < 10:
            raise AuthError("password must be at least 10 characters")
        with self.lock:
            self.users[name] = {"hash": hash_password(password, self.iters), "role": role}
            self._save()

    def remove(self, name: str) -> bool:
        with self.lock:
            ok = self.users.pop(name, None) is not None
            self._save()
            return ok

    def check(self, name: str, password: str) -> str | None:
        u = self.users.get(name)
        if u is None:
            verify_password(password, hash_password("x" * 10, 1000))          # equalise timing for unknown users
            return None
        return u["role"] if verify_password(password, u["hash"]) else None

    def listing(self) -> list:
        return [{"user": n, "role": u["role"]} for n, u in sorted(self.users.items())]

    def admins(self) -> int:
        return sum(1 for u in self.users.values() if u["role"] == "admin")


class LoginThrottle:
    """Lock a user name out for `lock_s` after `max_fail` failures inside `window_s`."""

    def __init__(self, max_fail: int = 5, window_s: float = 60.0, lock_s: float = 60.0, clock=time.time):
        self.max_fail, self.window, self.lock_s, self.clock = max_fail, window_s, lock_s, clock
        self.fails: dict[str, list] = {}
        self.locked: dict[str, float] = {}

    def blocked(self, key: str) -> bool:
        return self.locked.get(key, 0.0) > self.clock()

    def record(self, key: str, ok: bool) -> None:
        now = self.clock()
        if ok:
            self.fails.pop(key, None)
            return
        f = [t for t in self.fails.get(key, []) if now - t < self.window] + [now]
        self.fails[key] = f
        if len(f) >= self.max_fail:
            self.locked[key] = now + self.lock_s
            self.fails.pop(key, None)
