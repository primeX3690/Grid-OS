"""Decentralised identifiers, verifiable credentials and zero-knowledge proofs of key knowledge (design note, Layer 2).

* DID: ``did:gridos:<sha3-256(public key)[:32]>``; the DID document holds the key(s); resolution is a dictionary here (a ledger lookup in a mesh).
* Verifiable credential: claims about a DID (role, substation, validity) signed (Ed25519) by an issuer; ``verify_credential`` checks the
  signature, the subject DID, the validity window and the revocation list.
* ZKP: Schnorr proof of knowledge of the discrete log of a public value (non-interactive, Fiat-Shamir with SHA3-256), over the RFC 3526 2048-bit
  MODP group (prime-order subgroup of order q = (p-1)/2, generator 4 = 2^2). The challenge is bound to a verifier-supplied context (nonce, verifier
  id), so a recorded proof cannot be replayed to another verifier. ``prove_one_of`` / ``verify_one_of`` is the Cramer-Damgard-Schoenmakers OR-proof:
  "I hold the secret of ONE of these n registered device keys" without revealing which (anonymous membership of an authorised set).
Scope: these are textbook sigma protocols, correct and tested (soundness against a wrong secret, binding to context, simulator transcripts for the
OR-proof branches); there is no audit and no constant-time guarantee in Python. A Schnorr proof gives no security a signature does not already give;
what it adds is the anonymous-membership proof and keys that never sign anything linkable.
"""
from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, field

from gridos.l2_mesh.crypto import Identity, canonical, verify

P = int("""FFFFFFFF FFFFFFFF C90FDAA2 2168C234 C4C6628B 80DC1CD1 29024E08 8A67CC74 020BBEA6 3B139B22 514A0879 8E3404DD EF9519B3 CD3A431B
302B0A6D F25F1437 4FE1356D 6D51C245 E485B576 625E7EC6 F44C42E9 A637ED6B 0BFF5CB6 F406B7ED EE386BFB 5A899FA5 AE9F2411 7C4B1FE6 49286651 ECE45B3D
C2007CB8 A163BF05 98DA4836 1C55D39A 69163FA8 FD24CF5F 83655D23 DCA3AD96 1C62F356 208552BB 9ED52907 7096966D 670C354E 4ABC9804 F1746C08 CA18217C
32905E46 2E36CE3B E39E772C 180E8603 9B2783A2 EC07A28F B5C55DF0 6F4C52C9 DE2BCBF6 95581718 3995497C EA956AE5 15D22618 98FA0510 15728E5A 8AACAA68
FFFFFFFF FFFFFFFF""".replace("\n", "").replace(" ", ""), 16)
Q = (P - 1) // 2
G = 4


def _h(*parts) -> int:
    d = hashlib.sha3_256()
    for p in parts:
        b = p if isinstance(p, bytes) else str(p).encode()
        d.update(len(b).to_bytes(4, "big") + b)
    return int.from_bytes(d.digest(), "big") % Q


def keygen() -> tuple[int, int]:
    x = secrets.randbelow(Q - 1) + 1
    return x, pow(G, x, P)


def valid_public(y: int) -> bool:
    return 1 < y < P - 1 and pow(y, Q, P) == 1                  # in the order-q subgroup


# ----------------------------------------------------------------------------- Schnorr PoK
@dataclass
class SchnorrProof:
    t: int
    s: int


def prove(x: int, y: int, context: bytes) -> SchnorrProof:
    k = secrets.randbelow(Q - 1) + 1
    t = pow(G, k, P)
    c = _h(b"schnorr", G, y, t, context)
    return SchnorrProof(t, (k + c * x) % Q)


def verify_proof(y: int, proof: SchnorrProof, context: bytes) -> bool:
    if not valid_public(y) or not (1 < proof.t < P) or not (0 <= proof.s < Q):
        return False
    c = _h(b"schnorr", G, y, proof.t, context)
    return pow(G, proof.s, P) == (proof.t * pow(y, c, P)) % P


# ----------------------------------------------------------------------------- 1-of-n OR proof (CDS)
@dataclass
class OrProof:
    ts: list
    cs: list
    ss: list


def prove_one_of(x: int, index: int, ys: list[int], context: bytes) -> OrProof:
    n = len(ys)
    assert pow(G, x, P) == ys[index]
    cs = [0] * n; ss = [0] * n; ts = [0] * n
    for i in range(n):
        if i == index:
            continue
        cs[i] = secrets.randbelow(Q); ss[i] = secrets.randbelow(Q)
        ts[i] = (pow(G, ss[i], P) * pow(ys[i], (-cs[i]) % Q, P)) % P          # simulated transcript
    k = secrets.randbelow(Q - 1) + 1
    ts[index] = pow(G, k, P)
    c = _h(b"or", G, *ys, *ts, context)
    cs[index] = (c - sum(cs[i] for i in range(n) if i != index)) % Q
    ss[index] = (k + cs[index] * x) % Q
    return OrProof(ts, cs, ss)


def verify_one_of(ys: list[int], proof: OrProof, context: bytes) -> bool:
    n = len(ys)
    if not (len(proof.ts) == len(proof.cs) == len(proof.ss) == n) or not all(valid_public(y) for y in ys):
        return False
    c = _h(b"or", G, *ys, *proof.ts, context)
    if sum(proof.cs) % Q != c:
        return False
    return all(pow(G, proof.ss[i], P) == (proof.ts[i] * pow(ys[i], proof.cs[i], P)) % P for i in range(n))


# ----------------------------------------------------------------------------- DID + credentials
def did_of(public: bytes) -> str:
    return "did:gridos:" + hashlib.sha3_256(public).hexdigest()[:32]


@dataclass
class DidDocument:
    did: str
    public_ed25519: bytes
    zk_public: int | None = None
    service: dict = field(default_factory=dict)


class DidRegistry:
    def __init__(self) -> None:
        self.docs: dict[str, DidDocument] = {}
        self.revoked: set[str] = set()                   # credential ids

    def register(self, ident: Identity, zk_public: int | None = None, service: dict | None = None) -> DidDocument:
        d = DidDocument(did_of(ident.public), ident.public, zk_public, service or {})
        self.docs[d.did] = d
        return d

    def resolve(self, did: str) -> DidDocument | None:
        return self.docs.get(did)


def issue_credential(issuer: Identity, subject_did: str, claims: dict, not_before: float, not_after: float, cred_id: str) -> dict:
    body = {"id": cred_id, "issuer": did_of(issuer.public), "subject": subject_did, "claims": claims, "nbf": not_before, "exp": not_after}
    return {**body, "sig": issuer.sign(canonical(body)).hex()}


def verify_credential(cred: dict, registry: DidRegistry, now: float, required: dict | None = None) -> tuple[bool, str]:
    try:
        body = {k: cred[k] for k in ("id", "issuer", "subject", "claims", "nbf", "exp")}
        iss = registry.resolve(cred["issuer"])
        if iss is None:
            return False, "unknown issuer"
        if not verify(iss.public_ed25519, bytes.fromhex(cred["sig"]), canonical(body)):
            return False, "bad signature"
        if registry.resolve(cred["subject"]) is None:
            return False, "unknown subject"
        if not (cred["nbf"] <= now <= cred["exp"]):
            return False, "outside validity"
        if cred["id"] in registry.revoked:
            return False, "revoked"
        for k, v in (required or {}).items():
            if cred["claims"].get(k) != v:
                return False, f"claim {k} mismatch"
        return True, "ok"
    except (KeyError, ValueError, TypeError):
        return False, "malformed"
