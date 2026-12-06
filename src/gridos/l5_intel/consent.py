"""Consent-based data exchange API (V4 layer 5).

A data owner (the sender of a document) decides who may read what, for which purpose, until when — as a signed `Consent`. Revocation is a signed record and takes effect at once.
Access returns a *projection*: only the consented fields (e.g. quantities without sender identity, or only some series), never the whole document by default. Every decision,
allow or deny, goes to a hash-chained audit trail. Requests are evaluated against the registry's latest revision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gridos.l2_mesh.crypto import Identity, canonical, sha3, verify
from gridos.l5_intel.cim import CimRegistry, MarketDocument

FIELDS = frozenset({"identity", "period", "domains", "quantities", "business_type"})


class ConsentDenied(Exception):
    pass


@dataclass(frozen=True)
class Consent:
    id: str
    grantor: str                 # EIC of the data owner
    grantee: str                 # EIC of the requester
    purposes: tuple[str, ...]
    doc_types: tuple[str, ...]
    domains: tuple[str, ...]     # EIC domains the grant covers ("*" = all of the owner's)
    fields: tuple[str, ...]
    not_before: float
    not_after: float
    sig: bytes = b""

    def body(self) -> bytes:
        return canonical({"id": self.id, "g": self.grantor, "r": self.grantee, "p": list(self.purposes), "t": list(self.doc_types), "d": list(self.domains), "f": list(self.fields),
                          "nb": self.not_before, "na": self.not_after})


class ConsentLedger:
    def __init__(self, registry: CimRegistry) -> None:
        self.reg = registry
        self.consents: dict[str, Consent] = {}
        self.revoked: dict[str, float] = {}
        self.audit: list[dict] = []

    def grant(self, c: Consent, grantor_ident: Identity) -> Consent:
        if self.reg.keys.get(c.grantor) != grantor_ident.public:
            raise ConsentDenied("only the registered key of the data owner can grant consent")
        bad = set(c.fields) - FIELDS
        if bad:
            raise ConsentDenied(f"unknown fields {sorted(bad)}")
        if c.not_after <= c.not_before or not c.purposes:
            raise ConsentDenied("a consent needs a validity interval and at least one purpose")
        signed = Consent(**{**c.__dict__, "sig": grantor_ident.sign(c.body())})
        self.consents[c.id] = signed
        return signed

    def revoke(self, consent_id: str, grantor_ident: Identity, now: float) -> None:
        c = self.consents.get(consent_id)
        if c is None or self.reg.keys.get(c.grantor) != grantor_ident.public:
            raise ConsentDenied("unknown consent or not the grantor")
        self.revoked[consent_id] = now

    def _log(self, **e: Any) -> None:
        prev = self.audit[-1]["h"] if self.audit else sha3(b"consent-genesis")
        body = {"n": len(self.audit), "e": e, "prev": prev}
        self.audit.append({**body, "h": sha3(canonical(body))})

    def audit_ok(self) -> bool:
        prev = sha3(b"consent-genesis")
        for i, a in enumerate(self.audit):
            if a["prev"] != prev or a["n"] != i or a["h"] != sha3(canonical({"n": i, "e": a["e"], "prev": prev})):
                return False
            prev = a["h"]
        return True

    def _project(self, doc: MarketDocument, fields: set[str], domains: set[str]) -> dict:
        out: dict[str, Any] = {"mRID": doc.mrid, "revision": doc.revision, "type": doc.doc_type}
        if "identity" in fields:
            out["sender"] = doc.sender.eic
        if "period" in fields:
            out["period"] = [doc.period_start, doc.period_end]
        series = []
        for ts in doc.series:
            if "*" not in domains and not ({ts.in_domain, ts.out_domain} & domains):
                continue
            s: dict[str, Any] = {"mRID": ts.mrid}
            if "domains" in fields:
                s["in"], s["out"] = ts.in_domain, ts.out_domain
            if "business_type" in fields:
                s["businessType"] = ts.business_type
            if "quantities" in fields:
                s["unit"], s["points"] = ts.unit, [list(p) for p in ts.points]
            series.append(s)
        out["series"] = series
        return out

    def fetch(self, requester: str, mrid: str, purpose: str, now: float) -> dict:
        stored = self.reg.latest(mrid)
        if stored is None:
            self._log(op="fetch", who=requester, mrid=mrid, purpose=purpose, result="deny:not-found")
            raise ConsentDenied("no such document")
        doc = stored.doc
        if requester == doc.sender.eic:                                       # the owner sees everything it published
            self._log(op="fetch", who=requester, mrid=mrid, purpose=purpose, result="allow:owner")
            return self._project(doc, set(FIELDS), {"*"})
        for c in self.consents.values():
            if c.grantor != doc.sender.eic or c.grantee != requester:
                continue
            if c.id in self.revoked and self.revoked[c.id] <= now:
                continue
            if not verify(self.reg.keys[c.grantor], c.sig, c.body()) or not (c.not_before <= now <= c.not_after):
                continue
            if purpose not in c.purposes or doc.doc_type not in c.doc_types:
                continue
            doms = set(c.domains)
            if "*" not in doms and not any({ts.in_domain, ts.out_domain} & doms for ts in doc.series):
                continue
            self._log(op="fetch", who=requester, mrid=mrid, purpose=purpose, consent=c.id, fields=sorted(c.fields), result="allow")
            return self._project(doc, set(c.fields), doms)
        self._log(op="fetch", who=requester, mrid=mrid, purpose=purpose, result="deny:no-valid-consent")
        raise ConsentDenied("no valid consent for this requester, purpose, document type and time")
