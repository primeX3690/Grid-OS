"""Layer 2 — real X.509 v3 certificates and X.509 v2 CRLs (Ed25519), drop-in for the custom `pki` objects.

The v0.7 certificates were a JSON-signed private format. These are standard DER X.509: `openssl x509`, `openssl verify`, any HSM/CA tool can read them, and a
substation can be provisioned from an ordinary enterprise PKI. What is on the certificate:
  subject / issuer  CN = node or CA name            serial (random 63-bit, unique per authority)            validity (whole seconds; test clocks start at 0)
  BasicConstraints  CA:TRUE (+ pathLen) for authorities, CA:FALSE for nodes (critical)       KeyUsage  keyCertSign|cRLSign (CA) / digitalSignature (node), critical
  SubjectKeyIdentifier + AuthorityKeyIdentifier       SubjectAlternativeName  URI gridos:node/<name>    (nodes)
Chain validation is done here (not by an OS store) because the mesh runs on its own clock: signature of every link, validity window at `now`, issuer name
match, CA:TRUE + keyCertSign on every issuer, pathLen and `max_path`, and revocation by the issuer's latest CRL (CRL number must increase: replayed or
older lists are refused; a CRL must verify under the issuer certificate it claims). Same `verify(cert, chain, now)` / `apply_crl` / `issue` / `revoke`
API as `pki.py`, so `MeshNetwork(trust_store=...)` takes either.
Not here: OCSP, name constraints, policy mappings, certificate transparency, HSM-backed keys, post-quantum signatures (hybrid is in l2_mesh.pqc).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import secrets
from dataclasses import dataclass, field

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from .crypto import Identity
from .pki import PkiError

_UTC = dt.timezone.utc


def _ts(x: float, up: bool = False) -> dt.datetime:
    import math
    return dt.datetime.fromtimestamp(int(math.ceil(x) if up else math.floor(x)), tz=_UTC)


def _epoch(d: dt.datetime) -> float:
    return d.replace(tzinfo=_UTC).timestamp() if d.tzinfo is None else d.timestamp()


def _name(cn: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "GRID-OS"), x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def _cn(n: x509.Name) -> str:
    return n.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value


@dataclass(frozen=True)
class X509Certificate:
    der: bytes

    @property
    def x(self) -> x509.Certificate:
        return x509.load_der_x509_certificate(self.der)

    @property
    def subject(self) -> str:
        return _cn(self.x.subject)

    @property
    def issuer(self) -> str:
        return _cn(self.x.issuer)

    @property
    def serial(self) -> int:
        return self.x.serial_number

    @property
    def public(self) -> bytes:
        return self.x.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    @property
    def role(self) -> str:
        try:
            return "ca" if self.x.extensions.get_extension_for_class(x509.BasicConstraints).value.ca else "node"
        except x509.ExtensionNotFound:
            return "node"

    @property
    def not_before(self) -> float:
        return _epoch(self.x.not_valid_before_utc)

    @property
    def not_after(self) -> float:
        return _epoch(self.x.not_valid_after_utc)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.der).hexdigest()

    def pem(self) -> bytes:
        return self.x.public_bytes(serialization.Encoding.PEM)


@dataclass(frozen=True)
class X509Crl:
    der: bytes

    @property
    def x(self) -> x509.CertificateRevocationList:
        return x509.load_der_x509_crl(self.der)

    @property
    def issuer(self) -> str:
        return _cn(self.x.issuer)

    @property
    def number(self) -> int:
        return int(self.x.extensions.get_extension_for_class(x509.CRLNumber).value.crl_number)

    @property
    def revoked(self) -> frozenset:
        return frozenset(r.serial_number for r in self.x)


def _verify_sig(issuer_pub: Ed25519PublicKey, signature: bytes, tbs: bytes) -> bool:
    try:
        issuer_pub.verify(signature, tbs)
        return True
    except (InvalidSignature, ValueError):
        return False


class X509Authority:
    """A CA (root when `parent` is None) that issues X.509 certificates; keeps its own revocation list."""

    def __init__(self, name: str, parent: "X509Authority | None" = None, now: float = 0.0, valid_s: float = 3650 * 86400.0, path_length: int | None = None):
        self.name, self.parent = name, parent
        self.ident = Identity(name)
        self.revoked: dict = {}                       # serial -> revocation time
        self.crl_number = 0
        issuer_key = (parent.ident._sk if parent else self.ident._sk)
        issuer_name = _name(parent.name if parent else name)
        b = (x509.CertificateBuilder().subject_name(_name(name)).issuer_name(issuer_name).public_key(self.ident._sk.public_key())
             .serial_number(secrets.randbits(63) | 1).not_valid_before(_ts(now)).not_valid_after(_ts(now + valid_s, up=True))
             .add_extension(x509.BasicConstraints(ca=True, path_length=path_length), critical=True)
             .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False, data_encipherment=False, key_agreement=False,
                                          key_cert_sign=True, crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
             .add_extension(x509.SubjectKeyIdentifier.from_public_key(self.ident._sk.public_key()), critical=False))
        if parent:
            b = b.add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(parent.ident._sk.public_key()), critical=False)
        self.cert = X509Certificate(b.sign(issuer_key, None).public_bytes(serialization.Encoding.DER))

    def issue(self, subject: str, public: bytes, role: str = "node", now: float = 0.0, valid_s: float = 365 * 86400.0) -> X509Certificate:
        pub = Ed25519PublicKey.from_public_bytes(public)
        ca = role == "ca"
        b = (x509.CertificateBuilder().subject_name(_name(subject)).issuer_name(_name(self.name)).public_key(pub).serial_number(secrets.randbits(63) | 1)
             .not_valid_before(_ts(now)).not_valid_after(_ts(now + valid_s, up=True))
             .add_extension(x509.BasicConstraints(ca=ca, path_length=0 if ca else None), critical=True)
             .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False, data_encipherment=False, key_agreement=False,
                                          key_cert_sign=ca, crl_sign=ca, encipher_only=False, decipher_only=False), critical=True)
             .add_extension(x509.SubjectKeyIdentifier.from_public_key(pub), critical=False)
             .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(self.ident._sk.public_key()), critical=False))
        if not ca:
            b = (b.add_extension(x509.SubjectAlternativeName([x509.UniformResourceIdentifier(f"gridos:node/{subject}")]), critical=False)
                 .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH]), critical=False))
        return X509Certificate(b.sign(self.ident._sk, None).public_bytes(serialization.Encoding.DER))

    def revoke(self, serial: int, now: float = 0.0) -> X509Crl:
        self.revoked[serial] = now
        self.crl_number += 1
        b = (x509.CertificateRevocationListBuilder().issuer_name(_name(self.name)).last_update(_ts(now)).next_update(_ts(now + 7 * 86400.0, up=True))
             .add_extension(x509.CRLNumber(self.crl_number), critical=False))
        for s, t in self.revoked.items():
            b = b.add_revoked_certificate(x509.RevokedCertificateBuilder().serial_number(s).revocation_date(_ts(t)).build())
        return X509Crl(b.sign(self.ident._sk, None).public_bytes(serialization.Encoding.DER))


@dataclass
class X509TrustStore:
    roots: dict                                            # root name -> raw Ed25519 public key (or X509Certificate)
    crls: dict = field(default_factory=dict)
    max_path: int = 2

    def _root_pub(self, name: str) -> bytes | None:
        r = self.roots.get(name)
        return r.public if isinstance(r, X509Certificate) else r

    def apply_crl(self, crl: X509Crl, issuer_cert: X509Certificate) -> bool:
        try:
            x = crl.x
            ok = crl.issuer == issuer_cert.subject and _verify_sig(Ed25519PublicKey.from_public_bytes(issuer_cert.public), x.signature, x.tbs_certlist_bytes)
            number = crl.number
        except (ValueError, x509.ExtensionNotFound, Exception):
            return False
        if not ok:
            return False
        old = self.crls.get(crl.issuer)
        if old is not None and number <= old.number:
            return False
        self.crls[crl.issuer] = crl
        return True

    def _revoked(self, c: X509Certificate) -> bool:
        crl = self.crls.get(c.issuer)
        return crl is not None and c.serial in crl.revoked

    @staticmethod
    def _check_ca(c: X509Certificate) -> None:
        try:
            bc = c.x.extensions.get_extension_for_class(x509.BasicConstraints).value
            ku = c.x.extensions.get_extension_for_class(x509.KeyUsage).value
        except x509.ExtensionNotFound:
            raise PkiError(f"{c.subject} lacks CA constraints")
        if not bc.ca or not ku.key_cert_sign:
            raise PkiError(f"{c.subject} is not allowed to sign certificates")

    def verify(self, cert: X509Certificate, chain: list, now: float) -> None:
        """chain = [issuing CA cert, ..., (root optional)]; raises PkiError with the reason."""
        try:
            if cert.role != "node":
                raise PkiError("not a node certificate")
            cur, rest, depth = cert, list(chain), 0
            while True:
                if not cur.not_before <= now <= cur.not_after:
                    raise PkiError(f"certificate of {cur.subject} outside its validity window")
                if self._revoked(cur):
                    raise PkiError(f"certificate {cur.serial} of {cur.subject} is revoked")
                root_pub = self._root_pub(cur.issuer)
                if root_pub is not None and (cur.subject != cur.issuer or cur.public == root_pub):
                    if not _verify_sig(Ed25519PublicKey.from_public_bytes(root_pub), cur.x.signature, cur.x.tbs_certificate_bytes):
                        raise PkiError("bad signature from the root")
                    return
                issuer = next((c for c in rest if c.subject == cur.issuer), None)
                if issuer is None or issuer.role != "ca":
                    raise PkiError(f"no CA certificate for issuer {cur.issuer}")
                self._check_ca(issuer)
                if not _verify_sig(Ed25519PublicKey.from_public_bytes(issuer.public), cur.x.signature, cur.x.tbs_certificate_bytes):
                    raise PkiError(f"bad signature on certificate of {cur.subject}")
                try:
                    pl = issuer.x.extensions.get_extension_for_class(x509.BasicConstraints).value.path_length
                except x509.ExtensionNotFound:
                    pl = None
                if pl is not None and depth > pl:
                    raise PkiError("certificate path too long")
                depth += 1
                if depth > self.max_path:
                    raise PkiError("certificate path too long")
                rest.remove(issuer)
                cur = issuer
        except PkiError:
            raise
        except Exception as e:                                                 # malformed DER, unexpected structure: refuse, never crash the node
            raise PkiError(f"malformed certificate: {type(e).__name__}") from e
