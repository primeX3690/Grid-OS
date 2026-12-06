"""Hardware-security-module abstraction (design note block 4: HSMs and encrypted tunnels).

``Hsm`` is the interface the rest of GRID-OS signs through: keys are created INSIDE the module and are never returned; callers get
``sign`` / ``public`` / ``verify``. ``SoftHsm`` implements it in software (Ed25519 keys held in a private dict, PIN login with lock-out,
per-key usage policy, hash-chained audit log). It has the semantics of a token but NOT its tamper resistance: a process that can read this
interpreter's memory can read the keys. ``Pkcs11Hsm`` is a thin adapter for a real token through PyKCS11 (not installed here, not run).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.exceptions import InvalidSignature


class HsmError(Exception):
    pass


class Hsm:
    def login(self, pin: str) -> None: ...
    def generate(self, label: str, purpose: str = "sign") -> bytes: ...
    def sign(self, label: str, data: bytes) -> bytes: ...
    def public(self, label: str) -> bytes: ...


class SoftHsm(Hsm):
    def __init__(self, pin: str, max_failures: int = 3, clock=time.time):
        salt = os.urandom(16)
        self._pin = (salt, hashlib.scrypt(pin.encode(), salt=salt, n=2 ** 12, r=8, p=1, dklen=32))
        self._keys: dict[str, tuple[Ed25519PrivateKey, str]] = {}
        self._logged = False; self._fail = 0; self.max_failures = max_failures; self.locked = False
        self._clock = clock
        self.audit: list[dict] = []
        self._head = "0" * 64

    def _log(self, ev: str, **kw) -> None:
        rec = {"t": self._clock(), "ev": ev, **kw, "prev": self._head}
        self._head = hashlib.sha3_256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
        rec["hash"] = self._head
        self.audit.append(rec)

    def verify_audit(self) -> bool:
        h = "0" * 64
        for r in self.audit:
            body = {k: v for k, v in r.items() if k != "hash"}
            if body["prev"] != h or hashlib.sha3_256(json.dumps(body, sort_keys=True).encode()).hexdigest() != r["hash"]:
                return False
            h = r["hash"]
        return True

    def login(self, pin: str) -> None:
        if self.locked:
            self._log("login_refused_locked"); raise HsmError("token locked")
        salt, ref = self._pin
        ok = hmac.compare_digest(hashlib.scrypt(pin.encode(), salt=salt, n=2 ** 12, r=8, p=1, dklen=32), ref)
        if not ok:
            self._fail += 1; self._log("login_fail", n=self._fail)
            if self._fail >= self.max_failures:
                self.locked = True; self._log("locked")
            raise HsmError("bad PIN")
        self._fail = 0; self._logged = True; self._log("login_ok")

    def logout(self) -> None:
        self._logged = False; self._log("logout")

    def generate(self, label: str, purpose: str = "sign") -> bytes:
        if not self._logged:
            raise HsmError("not logged in")
        if label in self._keys:
            raise HsmError("label exists")
        sk = Ed25519PrivateKey.generate(); self._keys[label] = (sk, purpose)
        self._log("generate", label=label, purpose=purpose)
        return self.public(label)

    def public(self, label: str) -> bytes:
        return self._keys[label][0].public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    def sign(self, label: str, data: bytes) -> bytes:
        if not self._logged:
            raise HsmError("not logged in")
        k = self._keys.get(label)
        if k is None:
            raise HsmError("no such key")
        if k[1] != "sign":
            raise HsmError("key not usable for signing")
        self._log("sign", label=label, digest=hashlib.sha3_256(data).hexdigest())
        return k[0].sign(data)

    def export(self, label: str):       # non-exportable by construction
        raise HsmError("key is non-exportable")


class Pkcs11Hsm(Hsm):                    # pragma: no cover - needs a token
    def __init__(self, module_path: str, slot: int = 0):
        try:
            import PyKCS11
        except ImportError as e:
            raise HsmError("PyKCS11 is not installed") from e
        self.lib = PyKCS11.PyKCS11Lib(); self.lib.load(module_path); self.slot = slot; self.session = None

    def login(self, pin: str) -> None:
        self.session = self.lib.openSession(self.slot); self.session.login(pin)

    def sign(self, label: str, data: bytes) -> bytes:
        import PyKCS11
        key = self.session.findObjects([(PyKCS11.CKA_LABEL, label), (PyKCS11.CKA_CLASS, PyKCS11.CKO_PRIVATE_KEY)])[0]
        return bytes(self.session.sign(key, data, PyKCS11.Mechanism(PyKCS11.CKM_EDDSA, None)))


def verify(public: bytes, data: bytes, sig: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(sig, data)
        return True
    except (InvalidSignature, ValueError):
        return False
