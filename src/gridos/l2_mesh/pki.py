"""Layer 2 — PKI provisioning to replace trust-on-first-use: root CA -> issuing CA -> node certificates, validity windows, a signed revocation list.

A node's public key is accepted into a ledger only if it arrives in a certificate whose chain verifies up to a trusted root, every certificate is
inside its validity window and none is on the (CA-signed, numbered) revocation list. Certificates are Ed25519-signed canonical JSON, not X.509 — the
chain logic (path length, role 'ca' vs 'node', validity, revocation, rollover by serial) is what is modelled; a deployment would use X.509 + an HSM-backed
offline root. The provisioning *ceremony* (how a node's key reaches the CA, how the root key is guarded) is process, not code, and is out of scope.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .crypto import Identity, canonical, sha3, verify


class PkiError(Exception):
    pass


@dataclass(frozen=True)
class Certificate:
    subject: str
    public: bytes
    role: str                  # "ca" | "node"
    serial: int
    issuer: str
    not_before: float
    not_after: float
    sig: bytes = b""

    def body(self) -> bytes:
        return canonical({"s": self.subject, "k": self.public.hex(), "r": self.role, "n": self.serial, "i": self.issuer, "b": self.not_before, "a": self.not_after})

    @property
    def fingerprint(self) -> str:
        return sha3(self.body())[:16]


@dataclass
class Crl:
    issuer: str
    number: int
    revoked: tuple
    sig: bytes

    def body(self) -> bytes:
        return canonical({"i": self.issuer, "n": self.number, "r": sorted(self.revoked)})


class CertAuthority:
    def __init__(self, name: str, parent: "CertAuthority | None" = None, now: float = 0.0, valid_s: float = 10 * 365 * 86400.0):
        self.ident = Identity(name)
        self.name = name
        self._serial = 0
        self.revoked: set[int] = set()
        self.crl_number = 0
        if parent is None:
            self.cert = self._sign(Certificate(name, self.ident.public, "ca", 0, name, now, now + valid_s))          # self-signed root
        else:
            self.cert = parent.issue(name, self.ident.public, "ca", now, valid_s)

    def _sign(self, c: Certificate) -> Certificate:
        return Certificate(c.subject, c.public, c.role, c.serial, c.issuer, c.not_before, c.not_after, self.ident.sign(c.body()))

    def issue(self, subject: str, public: bytes, role: str = "node", now: float = 0.0, valid_s: float = 365 * 86400.0) -> Certificate:
        self._serial += 1
        return self._sign(Certificate(subject, public, role, self._serial, self.name, now, now + valid_s))

    def revoke(self, serial: int) -> Crl:
        self.revoked.add(serial)
        return self.crl()

    def crl(self) -> Crl:
        self.crl_number += 1
        c = Crl(self.name, self.crl_number, tuple(sorted(self.revoked)), b"")
        c.sig = self.ident.sign(c.body())
        return c


@dataclass
class TrustStore:
    roots: dict                                            # root name -> public key
    crls: dict = field(default_factory=dict)               # issuer name -> latest Crl
    max_path: int = 2                                      # CA certificates allowed between a root and a node (root -> issuing CA -> node)

    def apply_crl(self, crl: Crl, issuer_cert: Certificate) -> bool:
        if not verify(issuer_cert.public, crl.sig, crl.body()):
            return False
        old = self.crls.get(crl.issuer)
        if old is not None and crl.number <= old.number:
            return False                                   # stale or replayed list
        self.crls[crl.issuer] = crl
        return True

    def _revoked(self, c: Certificate) -> bool:
        crl = self.crls.get(c.issuer)
        return crl is not None and c.serial in crl.revoked

    def verify(self, cert: Certificate, chain: list, now: float) -> None:
        """chain = [issuing CA cert, ..., (root cert optional)]; raises PkiError with the reason."""
        if cert.role != "node":
            raise PkiError("not a node certificate")
        cur, rest, depth = cert, list(chain), 0
        while True:
            if not cur.not_before <= now <= cur.not_after:
                raise PkiError(f"certificate of {cur.subject} outside its validity window")
            if self._revoked(cur) and cur.serial != 0:
                raise PkiError(f"certificate {cur.serial} of {cur.subject} is revoked")
            if cur.issuer in self.roots and (cur.subject != cur.issuer or cur.public == self.roots[cur.issuer]):
                if not verify(self.roots[cur.issuer], cur.sig, cur.body()):
                    raise PkiError("bad signature from the root")
                return
            issuer = next((c for c in rest if c.subject == cur.issuer), None)
            if issuer is None or issuer.role != "ca":
                raise PkiError(f"no CA certificate for issuer {cur.issuer}")
            if not verify(issuer.public, cur.sig, cur.body()):
                raise PkiError(f"bad signature on certificate of {cur.subject}")
            depth += 1
            if depth > self.max_path:
                raise PkiError("certificate path too long")
            rest.remove(issuer)
            cur = issuer
