"""Pluggable cryptographic suites, a PKCS#11 hardware-security-module provider and data-residency enforcement for key custody.

* ``CryptoSuite``: signature algorithm + hash + AEAD + the PKCS#11 mechanism that implements it. Built in: ``ED25519`` (default), ``FIPS_140_3`` (NIST ECDSA P-256 /
  SHA-256, AES-256-GCM), ``FIPS_140_3_P384``, ``EU_EIDAS`` (ECDSA brainpoolP256r1 / SHA-256, AES-256-GCM; eIDAS implementing acts reference ETSI TS 119 312 - confirm the
  current list for your trust service). National/sovereign algorithms (SM2/SM3/SM4, GOST R 34.10, ...) are NOT bundled: register them with ``register_suite`` together with
  a signer/verifier from your approved library or HSM; the registry only enforces the interface.
* An algorithm being FIPS-*approved* is not the same as a module being FIPS 140-3 *validated*. ``module_validated`` is a flag the operator sets from the HSM's certificate; the
  code never claims it by itself.
* ``Pkcs11Provider``: keys are generated inside the token (non-extractable, sensitive) and only sign/public are exposed. The session object is injected so the logic is
  testable without hardware; ``open_pkcs11(module_path, slot, pin)`` builds a real PyKCS11 session (PyKCS11 is an optional dependency and is not imported otherwise).
* ``ResidencyPolicy``: a key partition tagged for a jurisdiction may only live in a provider whose declared ``region`` is allowed for it; signing for a jurisdiction in an
  unapproved provider is refused before any key operation happens.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
from dataclasses import dataclass, field

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, utils


class CryptoSuiteError(Exception):
    pass


class ResidencyError(Exception):
    pass


@dataclass(frozen=True)
class CryptoSuite:
    name: str
    sig: str                         # ed25519 | ecdsa
    curve: str = ""                  # P-256 | P-384 | brainpoolP256r1
    hash: str = "sha256"
    aead: str = "AES-256-GCM"
    pkcs11_mechanism: str = ""       # CKM_* name
    ec_params_der: bytes = b""       # DER OID for CKA_EC_PARAMS
    standards: str = ""
    module_validated: bool = False   # set by the operator from the HSM's FIPS 140-3 certificate, never inferred


_CURVES = {"P-256": ec.SECP256R1, "P-384": ec.SECP384R1, "brainpoolP256r1": ec.BrainpoolP256R1}
_HASHES = {"sha256": hashes.SHA256, "sha384": hashes.SHA384, "sha512": hashes.SHA512}

_SUITES: dict[str, CryptoSuite] = {}
_EXT: dict[str, tuple] = {}          # name -> (generate() -> handle, sign(handle, data), public(handle) -> bytes, verify(pub, data, sig) -> bool)
_lock = threading.Lock()


def register_suite(s: CryptoSuite, generate=None, sign=None, public=None, verify=None) -> None:
    """Add a suite. Built-in sig types need no callables; a custom ``sig`` (e.g. 'sm2') must supply all four."""
    with _lock:
        if s.sig not in ("ed25519", "ecdsa"):
            if not all((generate, sign, public, verify)):
                raise CryptoSuiteError(f"custom signature type {s.sig!r} needs generate/sign/public/verify callables")
            _EXT[s.name] = (generate, sign, public, verify)
        _SUITES[s.name] = s


def get_suite(name: str) -> CryptoSuite:
    try:
        return _SUITES[name]
    except KeyError:
        raise CryptoSuiteError(f"unknown crypto suite {name!r}; registered: {sorted(_SUITES)}") from None


def suites() -> list:
    return sorted(_SUITES)


register_suite(CryptoSuite("ED25519", "ed25519", pkcs11_mechanism="CKM_EDDSA", standards="RFC 8032"))
register_suite(CryptoSuite("FIPS_140_3", "ecdsa", "P-256", "sha256", pkcs11_mechanism="CKM_ECDSA_SHA256", ec_params_der=bytes.fromhex("06082A8648CE3D030107"),
                           standards="FIPS 186-5 ECDSA P-256, SHA-256, FIPS 197/SP 800-38D AES-256-GCM (algorithms approved; module validation is separate)"))
register_suite(CryptoSuite("FIPS_140_3_P384", "ecdsa", "P-384", "sha384", pkcs11_mechanism="CKM_ECDSA_SHA384", ec_params_der=bytes.fromhex("06052B81040022"), standards="FIPS 186-5 ECDSA P-384"))
register_suite(CryptoSuite("EU_EIDAS", "ecdsa", "brainpoolP256r1", "sha256", pkcs11_mechanism="CKM_ECDSA_SHA256", ec_params_der=bytes.fromhex("06092B2403030208010107"),
                           standards="ECDSA brainpoolP256r1 (RFC 5639) / SHA-256; check ETSI TS 119 312 for the cryptographic suites currently accepted"))


def _hash(s: CryptoSuite):
    return _HASHES[s.hash]()


def verify(suite: str | CryptoSuite, public: bytes, data: bytes, sig: bytes) -> bool:
    s = get_suite(suite) if isinstance(suite, str) else suite
    try:
        if s.sig == "ed25519":
            ed25519.Ed25519PublicKey.from_public_bytes(public).verify(sig, data)
        elif s.sig == "ecdsa":
            pub = ec.EllipticCurvePublicKey.from_encoded_point(_CURVES[s.curve](), public)
            pub.verify(_der(sig, s), data, ec.ECDSA(_hash(s)))
        else:
            return bool(_EXT[s.name][3](public, data, sig))
        return True
    except (InvalidSignature, ValueError, KeyError):
        return False


def _der(sig: bytes, s: CryptoSuite) -> bytes:
    """Accept DER or raw r||s (the PKCS#11 format) and return DER."""
    n = {"P-256": 32, "P-384": 48, "brainpoolP256r1": 32}[s.curve]
    if len(sig) == 2 * n:
        return utils.encode_dss_signature(int.from_bytes(sig[:n], "big"), int.from_bytes(sig[n:], "big"))
    return sig


# ---------------------------------------------------------------- providers
class KeyProvider:
    region = "unspecified"

    def generate(self, label: str, suite: str = "ED25519") -> bytes: ...
    def sign(self, label: str, data: bytes) -> bytes: ...
    def public(self, label: str) -> bytes: ...
    def suite_of(self, label: str) -> CryptoSuite: ...


class SoftwareProvider(KeyProvider):
    """In-process keys (development / tests / non-HSM edge). Not tamper resistant."""

    def __init__(self, region: str = "unspecified"):
        self.region, self._keys = region, {}

    def generate(self, label, suite="ED25519"):
        s = get_suite(suite)
        if label in self._keys:
            raise CryptoSuiteError(f"label {label!r} exists")
        if s.sig == "ed25519":
            k = ed25519.Ed25519PrivateKey.generate()
        elif s.sig == "ecdsa":
            k = ec.generate_private_key(_CURVES[s.curve]())
        else:
            k = _EXT[s.name][0]()
        self._keys[label] = (s, k)
        return self.public(label)

    def public(self, label):
        s, k = self._keys[label]
        if s.sig == "ed25519":
            return k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        if s.sig == "ecdsa":
            return k.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        return _EXT[s.name][2](k)

    def sign(self, label, data):
        s, k = self._keys[label]
        if s.sig == "ed25519":
            return k.sign(data)
        if s.sig == "ecdsa":
            return k.sign(data, ec.ECDSA(_hash(s)))
        return _EXT[s.name][1](k, data)

    def suite_of(self, label):
        return self._keys[label][0]


class Pkcs11Provider(KeyProvider):
    """Keys live in a PKCS#11 token. ``session`` must expose PyKCS11's ``generateKeyPair``, ``findObjects``, ``sign`` and ``getAttributeValue``;
    ``pk`` is the PyKCS11 module (injected for tests). Private keys are created CKA_SENSITIVE and not CKA_EXTRACTABLE."""

    def __init__(self, session, pk, region: str = "unspecified"):
        self.s, self.pk, self.region, self._suites = session, pk, region, {}

    def generate(self, label, suite="FIPS_140_3"):
        s = get_suite(suite)
        pk = self.pk
        if s.sig != "ecdsa":
            raise CryptoSuiteError("PKCS#11 provider supports ECDSA suites here; Ed25519/custom need a token that implements them (CKM_EDDSA) - add a suite mapping")
        pub_t = [(pk.CKA_CLASS, pk.CKO_PUBLIC_KEY), (pk.CKA_TOKEN, True), (pk.CKA_VERIFY, True), (pk.CKA_EC_PARAMS, tuple(s.ec_params_der)), (pk.CKA_LABEL, label)]
        prv_t = [(pk.CKA_CLASS, pk.CKO_PRIVATE_KEY), (pk.CKA_TOKEN, True), (pk.CKA_PRIVATE, True), (pk.CKA_SENSITIVE, True), (pk.CKA_EXTRACTABLE, False),
                 (pk.CKA_SIGN, True), (pk.CKA_LABEL, label)]
        self.s.generateKeyPair(pub_t, prv_t, mecha=pk.Mechanism(pk.CKM_EC_KEY_PAIR_GEN, None))
        self._suites[label] = s
        return self.public(label)

    def _find(self, label, cls):
        objs = self.s.findObjects([(self.pk.CKA_LABEL, label), (self.pk.CKA_CLASS, cls)])
        if not objs:
            raise CryptoSuiteError(f"no key {label!r} in token")
        return objs[0]

    def public(self, label):
        o = self._find(label, self.pk.CKO_PUBLIC_KEY)
        point = bytes(self.s.getAttributeValue(o, [self.pk.CKA_EC_POINT], True)[0])
        return point[2:] if len(point) > 2 and point[0] == 0x04 and point[1] == len(point) - 2 else point      # strip the DER OCTET STRING wrapper

    def sign(self, label, data):
        s = self._suites.get(label)
        if s is None:
            raise CryptoSuiteError("suite for this label is unknown to the provider; call generate() or bind()")
        mech = self.pk.Mechanism(getattr(self.pk, s.pkcs11_mechanism), None)
        return bytes(self.s.sign(self._find(label, self.pk.CKO_PRIVATE_KEY), data, mech))

    def bind(self, label: str, suite: str) -> None:
        self._suites[label] = get_suite(suite)

    def suite_of(self, label):
        return self._suites[label]


def open_pkcs11(module_path: str, slot: int, pin: str, region: str = "unspecified") -> Pkcs11Provider:  # pragma: no cover - needs a token and PyKCS11
    try:
        import PyKCS11 as pk
    except ImportError as e:
        raise CryptoSuiteError("PyKCS11 is not installed (pip install PyKCS11)") from e
    lib = pk.PyKCS11Lib(); lib.load(module_path)
    sess = lib.openSession(slot, pk.CKF_SERIAL_SESSION | pk.CKF_RW_SESSION); sess.login(pin)
    return Pkcs11Provider(sess, pk, region)


# ---------------------------------------------------------------- data residency for key custody
@dataclass
class ResidencyPolicy:
    """jurisdiction -> regions whose key stores may hold its keys. Anything not listed is denied (default deny)."""
    allowed: dict = field(default_factory=dict)
    require_validated_for: frozenset = frozenset()      # jurisdictions that need a module_validated suite

    def check(self, provider: KeyProvider, jurisdiction: str, suite: str | None = None) -> None:
        regs = self.allowed.get(jurisdiction)
        if not regs:
            raise ResidencyError(f"no residency rule for jurisdiction {jurisdiction!r} (default deny)")
        if provider.region not in regs:
            raise ResidencyError(f"keys for {jurisdiction} may not live in region {provider.region!r}; allowed: {sorted(regs)}")
        if suite and jurisdiction in self.require_validated_for and not get_suite(suite).module_validated:
            raise ResidencyError(f"{jurisdiction} requires a validated crypto module; suite {suite} is not marked module_validated")


class JurisdictionKeys:
    """Sign/verify per jurisdiction with residency enforced before any key operation. One label per (jurisdiction, purpose)."""

    def __init__(self, provider: KeyProvider, policy: ResidencyPolicy):
        self.p, self.policy = provider, policy

    def create(self, jurisdiction: str, purpose: str, suite: str = "ED25519") -> bytes:
        self.policy.check(self.p, jurisdiction, suite)
        return self.p.generate(f"{jurisdiction}:{purpose}", suite)

    def sign(self, jurisdiction: str, purpose: str, data: bytes) -> bytes:
        self.policy.check(self.p, jurisdiction, self.p.suite_of(f"{jurisdiction}:{purpose}").name)
        return self.p.sign(f"{jurisdiction}:{purpose}", data)
