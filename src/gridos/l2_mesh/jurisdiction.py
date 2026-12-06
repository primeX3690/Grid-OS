"""Multi-jurisdiction data isolation (V4 layer 2).

* Per-jurisdiction partitions with their own derived keys (HKDF from a master secret, info = jurisdiction code): a record sealed for IN cannot be opened with the EU key,
  and the compromise of one partition key says nothing about another. The AEAD additionally binds jurisdiction, classification and record id as associated data.
* Cross-jurisdiction access is denied by default. The only way across is a `Transfer` under an explicit bilateral rule (source, destination, classification, transform, agreement id,
  expiry). PERSONAL and CRITICAL data can cross only as `aggregate` (k-anonymity: at least k records, only numeric sums/means, no identifiers) or `anonymise` (identifiers dropped,
  timestamps and locations coarsened) — never as raw records.
* Every access decision (allow or deny) is appended to a hash-chained audit log whose tampering is detectable.
This is an engineering control set, not legal advice: which jurisdiction's law applies to which record is a compliance input (the policy table), not something code can decide.
"""
from __future__ import annotations

import enum
import json
import os
import time
from dataclasses import dataclass
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from gridos.l2_mesh.crypto import canonical, sha3


class Classification(enum.IntEnum):
    PUBLIC = 0
    INTERNAL = 1
    PERSONAL = 2         # customer / meter data
    CRITICAL = 3         # operational data of critical infrastructure


class AccessDenied(Exception):
    pass


@dataclass(frozen=True)
class Rule:
    src: str
    dst: str
    classification: Classification
    transform: str                  # none | aggregate | anonymise
    agreement_id: str
    expires: float
    k_min: int = 5


class AuditLog:
    def __init__(self) -> None:
        self.entries: list[dict] = []

    def append(self, event: dict) -> None:
        prev = self.entries[-1]["h"] if self.entries else sha3(b"audit-genesis")
        body = {"n": len(self.entries), "e": event, "prev": prev}
        self.entries.append({**body, "h": sha3(canonical(body))})

    def verify(self) -> bool:
        prev = sha3(b"audit-genesis")
        for i, e in enumerate(self.entries):
            body = {"n": i, "e": e["e"], "prev": prev}
            if e["prev"] != prev or e["n"] != i or e["h"] != sha3(canonical(body)):
                return False
            prev = e["h"]
        return True


@dataclass
class _Sealed:
    nonce: bytes
    ct: bytes
    classification: Classification


class DataVault:
    def __init__(self, master_secret: bytes, jurisdictions: list[str], rules: list[Rule] | None = None, now=time.time) -> None:
        if len(master_secret) < 32:
            raise ValueError("master secret must be at least 32 bytes")
        self._master = master_secret
        self.now = now
        self.store: dict[str, dict[str, _Sealed]] = {j: {} for j in jurisdictions}       # physically separate per-jurisdiction stores
        self.rules = list(rules or [])
        self.audit = AuditLog()

    def partition_key(self, jur: str) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"gridos-jurisdiction:" + jur.encode()).derive(self._master)

    @staticmethod
    def _aad(jur: str, cls: Classification, rid: str) -> bytes:
        return f"{jur}|{int(cls)}|{rid}".encode()

    def put(self, jur: str, rid: str, record: dict, classification: Classification) -> None:
        nonce = os.urandom(12)
        ct = AESGCM(self.partition_key(jur)).encrypt(nonce, canonical(record), self._aad(jur, classification, rid))
        self.store[jur][rid] = _Sealed(nonce, ct, classification)
        self.audit.append({"op": "put", "jur": jur, "rid": rid, "cls": int(classification)})

    def _open(self, jur: str, rid: str) -> tuple[dict, Classification]:
        s = self.store[jur][rid]
        return json.loads(AESGCM(self.partition_key(jur)).decrypt(s.nonce, s.ct, self._aad(jur, s.classification, rid))), s.classification

    def get(self, requester_jur: str, jur: str, rid: str, purpose: str) -> dict:
        if requester_jur != jur:
            self.audit.append({"op": "get", "from": requester_jur, "jur": jur, "rid": rid, "purpose": purpose, "result": "deny:cross-jurisdiction"})
            raise AccessDenied("raw records are not readable across jurisdictions; use a transfer under an agreement")
        rec, cls = self._open(jur, rid)
        self.audit.append({"op": "get", "from": requester_jur, "jur": jur, "rid": rid, "purpose": purpose, "result": "allow"})
        return rec

    # ---- transfers ----------------------------------------------------------------------------------------------------------------------
    def _rule(self, src: str, dst: str, cls: Classification) -> Rule | None:
        now = self.now()
        best = [r for r in self.rules if r.src == src and r.dst == dst and r.classification >= cls and r.expires > now and r.classification == cls]
        return best[0] if best else None

    def transfer(self, src: str, dst: str, rids: list[str], purpose: str, fields: list[str] | None = None) -> dict:
        recs = [(rid, *self._open(src, rid)) for rid in rids]
        if not recs:
            raise AccessDenied("nothing to transfer")
        top = max(c for _, _, c in recs)
        rule = self._rule(src, dst, top)
        if rule is None:
            self.audit.append({"op": "transfer", "src": src, "dst": dst, "n": len(rids), "cls": int(top), "purpose": purpose, "result": "deny:no-agreement"})
            raise AccessDenied(f"no valid agreement for {src}->{dst} at classification {top.name}")
        if top >= Classification.PERSONAL and rule.transform == "none":
            self.audit.append({"op": "transfer", "src": src, "dst": dst, "n": len(rids), "cls": int(top), "purpose": purpose, "result": "deny:raw-forbidden"})
            raise AccessDenied("personal/critical records may not cross as raw data")
        if rule.transform == "none":
            out: Any = [r for _, r, _ in recs]
        elif rule.transform == "aggregate":
            if len(recs) < rule.k_min:
                self.audit.append({"op": "transfer", "src": src, "dst": dst, "n": len(rids), "cls": int(top), "purpose": purpose, "result": "deny:k-anonymity"})
                raise AccessDenied(f"aggregate needs at least {rule.k_min} records (k-anonymity), got {len(recs)}")
            keys = fields or sorted({k for _, r, _ in recs for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
            out = {"n": len(recs), **{f"sum_{k}": sum(r.get(k, 0) for _, r, _ in recs) for k in keys}, **{f"mean_{k}": sum(r.get(k, 0) for _, r, _ in recs) / len(recs) for k in keys}}
        elif rule.transform == "anonymise":
            out = [self._anonymise(r) for _, r, _ in recs]
        else:
            raise AccessDenied(f"unknown transform {rule.transform}")
        self.audit.append({"op": "transfer", "src": src, "dst": dst, "n": len(rids), "cls": int(top), "purpose": purpose, "agreement": rule.agreement_id, "transform": rule.transform, "result": "allow"})
        return {"agreement": rule.agreement_id, "transform": rule.transform, "data": out}

    @staticmethod
    def _anonymise(r: dict) -> dict:
        drop = {"id", "meter_id", "customer", "name", "address", "phone", "email", "did"}
        out = {k: v for k, v in r.items() if k not in drop}
        if "ts" in out:
            out["ts"] = int(out["ts"]) // 3600 * 3600                  # hour resolution
        if "lat" in out and "lon" in out:
            out["lat"], out["lon"] = round(float(out["lat"]), 1), round(float(out["lon"]), 1)    # ~11 km cell
        return out
