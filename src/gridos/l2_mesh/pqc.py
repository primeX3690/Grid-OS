"""Layer 2 — post-quantum key establishment + authenticated channel.

Backends
  * LiboqsKEM  : ML-KEM-768 / Kyber768 via liboqs-python (real PQC) — `pip install gridos[pqc]`
  * KyberPyKEM : ML-KEM-768 pure-Python fallback (`pip install kyber-py`)
  * X25519KEM  : classical fallback (NOT quantum-resistant)
  * HybridKEM  : PQC + X25519 combined through HKDF (secure if either holds)

`default_kem()` reports honestly whether PQC is active (`.pqc_active`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


class X25519KEM:
    name, pqc_active = "X25519", False

    def keygen(self):
        sk = X25519PrivateKey.generate()
        pk = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return pk, sk

    def encaps(self, pk: bytes):
        eph = X25519PrivateKey.generate()
        ss = eph.exchange(X25519PublicKey.from_public_bytes(pk))
        ct = eph.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return ct, ss

    def decaps(self, sk, ct: bytes) -> bytes:
        return sk.exchange(X25519PublicKey.from_public_bytes(ct))


class LiboqsKEM:
    pqc_active = True

    def __init__(self, alg: str | None = None):
        import oqs  # type: ignore  # raises ImportError if unavailable
        self._oqs = oqs
        enabled = oqs.get_enabled_kem_mechanisms()
        self.name = alg or next(a for a in ("ML-KEM-768", "Kyber768") if a in enabled)

    def keygen(self):
        kem = self._oqs.KeyEncapsulation(self.name)
        return kem.generate_keypair(), kem

    def encaps(self, pk: bytes):
        with self._oqs.KeyEncapsulation(self.name) as kem:
            return kem.encap_secret(pk)

    def decaps(self, sk, ct: bytes) -> bytes:
        return sk.decap_secret(ct)


class KyberPyKEM:
    """ML-KEM-768 (FIPS 203) via the pure-Python `kyber-py` package (pip install kyber-py).
    Real post-quantum algorithm, but NOT constant-time/audited: use liboqs for production."""
    pqc_active = True
    name = "ML-KEM-768(kyber-py)"

    def __init__(self):
        from kyber_py.ml_kem import ML_KEM_768  # type: ignore
        self._k = ML_KEM_768

    def keygen(self):
        ek, dk = self._k.keygen()
        return ek, dk

    def encaps(self, pk: bytes):
        ss, ct = self._k.encaps(pk)
        return ct, ss

    def decaps(self, sk, ct: bytes) -> bytes:
        return self._k.decaps(sk, ct)


class HybridKEM:
    def __init__(self, pqc, classical):
        self.pqc, self.classical = pqc, classical
        self.name = f"{pqc.name}+{classical.name}"
        self.pqc_active = pqc.pqc_active

    def keygen(self):
        (ppk, psk), (cpk, csk) = self.pqc.keygen(), self.classical.keygen()
        return (ppk, cpk), (psk, csk)

    @staticmethod
    def _kdf(a: bytes, b: bytes) -> bytes:
        return HKDF(hashes.SHA256(), 32, None, b"gridos-l2-hybrid-kem").derive(a + b)

    def encaps(self, pk):
        (pct, pss), (cct, css) = self.pqc.encaps(pk[0]), self.classical.encaps(pk[1])
        return (pct, cct), self._kdf(pss, css)

    def decaps(self, sk, ct):
        return self._kdf(self.pqc.decaps(sk[0], ct[0]), self.classical.decaps(sk[1], ct[1]))


def default_kem():
    """liboqs (preferred) -> pure-python ML-KEM -> classical X25519 (flagged pqc_active=False)."""
    for backend in (LiboqsKEM, KyberPyKEM):
        try:
            return HybridKEM(backend(), X25519KEM())
        except Exception:
            continue
    return X25519KEM()


CIPHERS = ("chacha20poly1305", "aes256gcm")


@dataclass
class SecureChannel:
    """AEAD channel keyed from a KEM shared secret.

    ``cipher``: "chacha20poly1305" (default, unchanged) or "aes256gcm" (AES-256-GCM, the substation-link profile in
    the design note: AES-256 data protection + Kyber key establishment).  The key is derived with HKDF-SHA256 with a
    cipher-specific label, so the two ciphers never share a key even from the same shared secret.
    """
    key: bytes
    cipher: str = "chacha20poly1305"

    def __post_init__(self) -> None:
        if self.cipher == "chacha20poly1305":
            self._aead = ChaCha20Poly1305(HKDF(hashes.SHA256(), 32, None, b"gridos-l2-aead").derive(self.key))
        elif self.cipher == "aes256gcm":
            self._aead = AESGCM(HKDF(hashes.SHA256(), 32, None, b"gridos-l2-aes256gcm").derive(self.key))
        else:
            raise ValueError(f"unknown cipher {self.cipher!r}; choose from {CIPHERS}")

    def seal(self, plaintext: bytes, aad: bytes = b"") -> bytes:
        nonce = os.urandom(12)
        return nonce + self._aead.encrypt(nonce, plaintext, aad)

    def open(self, blob: bytes, aad: bytes = b"") -> bytes:
        return self._aead.decrypt(blob[:12], blob[12:], aad)
