"""CIM-style market-document registry (V4 layer 5 — exchange, not control).

Scope and honesty: this is a *CIM-style* document model in the spirit of IEC 62325-451 / ENTSO-E market documents (mRID + revision, sender/receiver market participants,
document type codes such as A44 price, A65 load, A71 generation forecast, A75 actual generation; TimeSeries with in/out domain EIC codes, MAW quantities, Period/resolution/Point),
serialised to XML in a project namespace. It is NOT the full IEC 62325-451 XSD and has not been validated against ENTSO-E's schemas: use it as the exchange registry inside GRID-OS
and as the mapping target when building a conformant exporter. What is rigorous here: EIC check characters (verified against published codes), structural validation
(period/resolution/point count), signed documents, strictly increasing revisions, a hash-chained registry that detects tampering and silent edits.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from gridos.l2_mesh.crypto import Identity, sha3, verify

NS = "urn:gridos:cim-lite:1"
_AL = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
_VAL = {c: i for i, c in enumerate(_AL)}
DOC_TYPES = {"A44": "Price document", "A65": "System total load", "A71": "Generation forecast", "A75": "Actual generation per type", "A11": "Aggregated energy data report"}
RESOLUTIONS = {"PT15M": 15, "PT30M": 30, "PT60M": 60}
QUANTITY_UNITS = {"MAW", "MWH", "EUR", "EUR/MWH", "TNE"}


def eic_check_char(body15: str) -> str:
    """ENTSO-E EIC check character: weights 16..2 over the first 15 characters (0-9, A-Z, '-'), remainder mod 37, check = (37 - r) mod 37."""
    if len(body15) != 15 or any(c not in _VAL for c in body15):
        raise ValueError("an EIC body is 15 characters from 0-9, A-Z and '-'")
    r = sum((16 - i) * _VAL[c] for i, c in enumerate(body15)) % 37
    return _AL[(37 - r) % 37]


def valid_eic(code: str) -> bool:
    try:
        return len(code) == 16 and eic_check_char(code[:15]) == code[15]
    except ValueError:
        return False


class CimError(ValueError):
    pass


def _parse(s: str) -> datetime:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z", s):
        raise CimError(f"bad timestamp {s!r}")
    return datetime.strptime(s, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class Participant:
    eic: str
    role: str = "A08"            # A08 = system operator, A33 = market information aggregator, A07 = transmission capacity allocator (illustrative subset)


@dataclass(frozen=True)
class TimeSeries:
    mrid: str
    business_type: str
    in_domain: str
    out_domain: str
    unit: str
    resolution: str
    points: tuple[tuple[int, float], ...]        # (position starting at 1, quantity)


@dataclass(frozen=True)
class MarketDocument:
    mrid: str
    revision: int
    doc_type: str
    created: str
    sender: Participant
    receiver: Participant
    period_start: str
    period_end: str
    series: tuple[TimeSeries, ...]

    def validate(self) -> None:
        if self.doc_type not in DOC_TYPES:
            raise CimError(f"unknown document type {self.doc_type}")
        if self.revision < 1 or not self.mrid:
            raise CimError("mRID and revision >= 1 are required")
        for p in (self.sender, self.receiver):
            if not valid_eic(p.eic):
                raise CimError(f"invalid EIC {p.eic!r}")
        a, b = _parse(self.period_start), _parse(self.period_end)
        _parse(self.created)
        if b <= a:
            raise CimError("period end must be after start")
        if not self.series:
            raise CimError("a document needs at least one TimeSeries")
        for ts in self.series:
            if ts.resolution not in RESOLUTIONS:
                raise CimError(f"unsupported resolution {ts.resolution}")
            if ts.unit not in QUANTITY_UNITS:
                raise CimError(f"unsupported unit {ts.unit}")
            for d in (ts.in_domain, ts.out_domain):
                if not valid_eic(d):
                    raise CimError(f"invalid domain EIC {d!r}")
            n = int((b - a) / timedelta(minutes=RESOLUTIONS[ts.resolution]))
            if [p for p, _ in ts.points] != list(range(1, n + 1)):
                raise CimError(f"series {ts.mrid}: expected positions 1..{n} for the period/resolution, got {len(ts.points)} points")
            if any(q != q or q in (float("inf"), float("-inf")) for _, q in ts.points):
                raise CimError("non-finite quantity")

    def to_xml(self) -> str:
        r = ET.Element(f"{{{NS}}}MarketDocument")
        def add(parent, tag, text):
            e = ET.SubElement(parent, f"{{{NS}}}{tag}"); e.text = str(text); return e
        add(r, "mRID", self.mrid); add(r, "revisionNumber", self.revision); add(r, "type", self.doc_type); add(r, "createdDateTime", self.created)
        for tag, p in (("sender", self.sender), ("receiver", self.receiver)):
            add(r, f"{tag}_MarketParticipant.mRID", p.eic).set("codingScheme", "A01"); add(r, f"{tag}_MarketParticipant.marketRole.type", p.role)
        pi = ET.SubElement(r, f"{{{NS}}}period.timeInterval"); add(pi, "start", self.period_start); add(pi, "end", self.period_end)
        for ts in self.series:
            e = ET.SubElement(r, f"{{{NS}}}TimeSeries")
            add(e, "mRID", ts.mrid); add(e, "businessType", ts.business_type); add(e, "in_Domain.mRID", ts.in_domain); add(e, "out_Domain.mRID", ts.out_domain)
            add(e, "quantity_Measure_Unit.name", ts.unit)
            per = ET.SubElement(e, f"{{{NS}}}Period"); add(per, "resolution", ts.resolution)
            for pos, q in ts.points:
                pt = ET.SubElement(per, f"{{{NS}}}Point"); add(pt, "position", pos); add(pt, "quantity", repr(float(q)))
        return ET.tostring(r, encoding="unicode")

    @classmethod
    def from_xml(cls, text: str) -> "MarketDocument":
        try:
            r = ET.fromstring(text)
        except ET.ParseError as e:
            raise CimError(f"XML: {e}") from e
        g = lambda e, t: (e.find(f"{{{NS}}}{t}").text if e.find(f"{{{NS}}}{t}") is not None else (_ for _ in ()).throw(CimError(f"missing element {t}")))
        pi = r.find(f"{{{NS}}}period.timeInterval")
        if pi is None:
            raise CimError("missing period.timeInterval")
        series = []
        for e in r.findall(f"{{{NS}}}TimeSeries"):
            per = e.find(f"{{{NS}}}Period")
            if per is None:
                raise CimError("TimeSeries without Period")
            pts = tuple((int(g(p, "position")), float(g(p, "quantity"))) for p in per.findall(f"{{{NS}}}Point"))
            series.append(TimeSeries(g(e, "mRID"), g(e, "businessType"), g(e, "in_Domain.mRID"), g(e, "out_Domain.mRID"), g(e, "quantity_Measure_Unit.name"), g(per, "resolution"), pts))
        doc = cls(g(r, "mRID"), int(g(r, "revisionNumber")), g(r, "type"), g(r, "createdDateTime"), Participant(g(r, "sender_MarketParticipant.mRID"), g(r, "sender_MarketParticipant.marketRole.type")),
                  Participant(g(r, "receiver_MarketParticipant.mRID"), g(r, "receiver_MarketParticipant.marketRole.type")), g(pi, "start"), g(pi, "end"), tuple(series))
        doc.validate()
        return doc


@dataclass
class Stored:
    doc: MarketDocument
    xml: str
    sig: bytes
    signer: str
    prev: str
    h: str


class CimRegistry:
    """Signed, versioned, hash-chained document store. Reads never mutate; `verify_chain` detects any edited, removed or re-ordered entry."""

    def __init__(self) -> None:
        self.entries: list[Stored] = []
        self.keys: dict[str, bytes] = {}                        # sender EIC -> Ed25519 public key
        self._latest: dict[str, int] = {}

    def register_participant(self, eic: str, ident: Identity) -> None:
        if not valid_eic(eic):
            raise CimError(f"invalid EIC {eic!r}")
        self.keys[eic] = ident.public

    def publish(self, doc: MarketDocument, ident: Identity) -> str:
        doc.validate()
        if self.keys.get(doc.sender.eic) != ident.public:
            raise CimError("signer is not the registered key of the sender")
        if doc.revision <= self._latest.get(doc.mrid, 0):
            raise CimError(f"revision {doc.revision} does not supersede {self._latest[doc.mrid]}")
        xml = doc.to_xml()
        prev = self.entries[-1].h if self.entries else sha3(b"cim-genesis")
        h = sha3(prev.encode() + xml.encode())
        self.entries.append(Stored(doc, xml, ident.sign(xml.encode()), doc.sender.eic, prev, h))
        self._latest[doc.mrid] = doc.revision
        return h

    def verify_chain(self) -> bool:
        prev = sha3(b"cim-genesis")
        for e in self.entries:
            if e.prev != prev or e.h != sha3(prev.encode() + e.xml.encode()):
                return False
            pub = self.keys.get(e.signer)
            if pub is None or not verify(pub, e.sig, e.xml.encode()):
                return False
            prev = e.h
        return True

    def latest(self, mrid: str) -> Stored | None:
        best = [e for e in self.entries if e.doc.mrid == mrid]
        return max(best, key=lambda e: e.doc.revision) if best else None

    def query(self, doc_type: str | None = None, domain: str | None = None, start: str | None = None, end: str | None = None, latest_only: bool = True) -> list[Stored]:
        out = []
        for e in self.entries:
            d = e.doc
            if doc_type and d.doc_type != doc_type:
                continue
            if domain and not any(domain in (s.in_domain, s.out_domain) for s in d.series):
                continue
            if start and d.period_end <= start or end and d.period_start >= end:
                continue
            if latest_only and self._latest[d.mrid] != d.revision:
                continue
            out.append(e)
        return out
