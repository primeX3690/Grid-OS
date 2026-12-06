"""Layer 2 — signature batching by Merkle commitment: one Ed25519 signature authenticates up to N transactions.

An issuer collects the canonical bodies of N transactions, builds a SHA3-256 Merkle tree (leaf = H(0x00 || body), node = H(0x01 || l || r),
an odd node is promoted unchanged), signs  DOMAIN || N || root  once and attaches to every transaction its inclusion proof as the
signature field (magic 'BATCH1' | N | root | root-signature | proof path). A verifier checks the root signature once per batch (cached)
and then only N x log2(N) hashes. Properties: every transaction stays individually verifiable and attributable (root signature + path);
N is signed, so a path cannot be re-used against a differently shaped tree.
This is Merkle batching, not randomized Ed25519 batch verification (the `cryptography` library does not expose that primitive).
Cost: a transaction waits until its batch is sealed (latency up to the batch window) and one lost proof makes one transaction unverifiable.
"""
from __future__ import annotations

import hashlib
import struct

from .crypto import Identity, verify

DOMAIN = b"gridos-batch-v1"
MAGIC = b"BATCH1"


def _h(prefix: bytes, *parts: bytes) -> bytes:
    return hashlib.sha3_256(prefix + b"".join(parts)).digest()


def merkle_levels(leaves: list[bytes]) -> list[list[bytes]]:
    lv = [leaves]
    while len(lv[-1]) > 1:
        cur, nxt = lv[-1], []
        for i in range(0, len(cur), 2):
            nxt.append(_h(b"\x01", cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i])
        lv.append(nxt)
    return lv


def proof_for(levels: list[list[bytes]], idx: int) -> list[tuple[int, bytes]]:
    path = []
    for lv in levels[:-1]:
        sib = idx ^ 1
        if sib < len(lv):
            path.append((idx & 1, lv[sib]))                       # 1: our node is the right child
        idx //= 2
    return path


def root_from(leaf: bytes, path: list[tuple[int, bytes]]) -> bytes:
    cur = leaf
    for side, sib in path:
        cur = _h(b"\x01", sib, cur) if side else _h(b"\x01", cur, sib)
    return cur


def seal_batch(ident: Identity, bodies: list[bytes]) -> list[bytes]:
    """-> one signature-field value per body."""
    leaves = [_h(b"\x00", b) for b in bodies]
    lv = merkle_levels(leaves)
    root, n = lv[-1][0], len(bodies)
    rsig = ident.sign(DOMAIN + struct.pack("!I", n) + root)
    out = []
    for i in range(n):
        path = proof_for(lv, i)
        out.append(MAGIC + struct.pack("!IB", n, len(path)) + root + rsig + b"".join(bytes([s]) + h for s, h in path))
    return out


def verify_batch_sig(public: bytes, sigfield: bytes, body: bytes, cache: set) -> tuple[bool, bool]:
    """-> (valid, signature_check_performed). The root signature is verified once per (public, root, N)."""
    try:
        n, plen = struct.unpack_from("!IB", sigfield, 6)
        root, rsig = sigfield[11:43], sigfield[43:107]
        rest = sigfield[107:]
        if len(rest) != plen * 33 or n < 1 or len(rsig) != 64:
            return False, False
        path = [(rest[i * 33], rest[i * 33 + 1:(i + 1) * 33]) for i in range(plen)]
        if any(s not in (0, 1) for s, _ in path):
            return False, False
    except struct.error:
        return False, False
    if root_from(_h(b"\x00", body), path) != root:
        return False, False
    key = (public, root, n)
    if key in cache:
        return True, False
    if verify(public, rsig, DOMAIN + struct.pack("!I", n) + root):
        cache.add(key)
        return True, True
    return False, True
