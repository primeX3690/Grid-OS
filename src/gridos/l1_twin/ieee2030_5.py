"""Layer 1 — IEEE 2030.5 (SEP 2.0) DER adapter: a server (utility/aggregator side), a client (DER/gateway side) and the mapping to GRID-OS setpoints.

Resources (namespace urn:ieee:std:2030.5:ns, media types application/sep+xml and application/sep-exi):
DeviceCapability /dcap, Time /tm, EndDeviceList /edev (GET; POST = EndDevice registration), EndDevice /edev/{i}, Registration /edev/{i}/rg,
FunctionSetAssignmentsList /edev/{i}/fsa, FunctionSetAssignments /fsa/{k} (+ its DERProgramList /fsa/{k}/derp), DERList /edev/{i}/der,
DERStatus / DERSettings / DERAvailability / DERCapability under /edev/{i}/der/0/{ders,derg,dera,dercap} (GET + PUT), DERProgramList /derp,
DERProgram /derp/{p}, DERControlList /derp/{p}/derc, ActiveDERControlList /derp/{p}/actderc, DefaultDERControl /derp/{p}/dderc,
Response /rsp (POST: DER event responses), MirrorUsagePoint /mup (POST) and meter readings (POST).

Schema layer (``SCHEMA``, ``validate``, ``encode``, ``decode``): every resource the server validates or emits is described as its XSD *sequence*
(element order, scalar type with range, required flag, nested complex types). Inbound PUT/POST bodies are validated against it (order,
required elements, types, ranges, SFDI/PIN check digits) and refused with 400 on any violation; outbound documents are generated from it in
schema order. Schema order + typed values is exactly what a schema-informed EXI (W3C EXI 1.0, strict) codec needs, so the EXI media type is
supported by negotiation: plug in a codec object (``encode(xml) -> bytes``, ``decode(bytes) -> xml``, e.g. a wrapper around EXIficient built
from the 2030.5 XSD) and the server serves/accepts ``application/sep-exi``; without one it answers 406 (GET) / 415 (PUT/POST) instead of
guessing. The EXI bit-level codec itself is NOT bundled.

Profiles: ``strict=True`` is the published 2030.5 shape (mRID = 32 hex digits, no extension elements). The default GRID-OS profile accepts
short mRIDs and keeps one legacy extension element, ``primacy`` inside DERControl (the standard carries primacy on DERProgram; GRID-OS also
groups controls into one DERProgram per primacy so standard clients see the standard structure).

Registration (2030.5 §6.11/§8.3 style, out-of-band PIN): the operator provisions LFDI -> PIN; the device POSTs its EndDevice (lFDI, sFDI,
changedTime), the server checks that sFDI is derived from lFDI (first 36 bits + check digit) and that the LFDI was provisioned, then the device
reads Registration and compares the PIN before trusting any function set. LFDI = first 160 bits of SHA-256 over the device certificate (DER).

DERControl events carry interval, EventStatus and DERControlBase (opModConnect, opModEnergize, opModFixedW [signed 0.01 %],
opModMaxLimW [0.01 %], opModTargetW [ActivePower value x 10^multiplier], rampTms); the server marks events scheduled / active / cancelled /
superseded (lower primacy number wins; equal primacy: the newer creationTime wins).

NOT implemented: the TLS 1.2 ECDHE-ECDSA-AES128-CCM8 mutual-certificate transport (HTTP only here, run behind the platform's TLS terminator),
subscription/notification, event randomisation, DER curves (volt-var etc.), billing/pricing function sets, and the EXI codec itself.
Not run through the SunSpec/CSIP conformance suite: an adapter prototype, not a certified implementation.
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import request as urlreq
from urllib.error import HTTPError

NS = "urn:ieee:std:2030.5:ns"
MEDIA = "application/sep+xml"
MEDIA_EXI = "application/sep-exi"
SCHEDULED, ACTIVE, CANCELLED, SUPERSEDED = 0, 1, 2, 4
# DER control Response status codes (2030.5 Table 27, subset)
RSP_RECEIVED, RSP_STARTED, RSP_COMPLETED, RSP_OPTED_OUT, RSP_CANCELLED, RSP_SUPERSEDED = 1, 2, 3, 4, 6, 7


def q(tag: str) -> str:
    return f"{{{NS}}}{tag}"


def _el(parent, tag, text=None, **attrs):
    e = ET.SubElement(parent, q(tag), {k: str(v) for k, v in attrs.items()})
    if text is not None:
        e.text = str(text)
    return e


def _root(tag, **attrs):
    ET.register_namespace("", NS)
    return ET.Element(q(tag), {k: str(v) for k, v in attrs.items()})


def to_xml(e) -> bytes:
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(e)


def local(tag: str) -> str:
    return tag.split("}", 1)[1] if tag.startswith("{") else tag


# ======================================================================================================== schema layer
class SchemaError(ValueError):
    pass


def _int_range(lo, hi):
    return ("int", lo, hi)


SCALAR = {
    "UInt8": _int_range(0, 2**8 - 1), "UInt16": _int_range(0, 2**16 - 1), "UInt32": _int_range(0, 2**32 - 1), "UInt40": _int_range(0, 2**40 - 1),
    "Int8": _int_range(-2**7, 2**7 - 1), "Int16": _int_range(-2**15, 2**15 - 1), "Int32": _int_range(-2**31, 2**31 - 1),
    "Int48": _int_range(-2**47, 2**47 - 1), "TimeType": _int_range(-2**63, 2**63 - 1),
    "PerCent": _int_range(0, 10000), "SignedPerCent": _int_range(-10000, 10000), "PINType": _int_range(0, 999999),
    "SFDIType": _int_range(0, 999999999999),
    "boolean": ("bool",), "String32": ("str", 32), "String192": ("str", 192),
    "HexBinary8": ("hex", 2), "HexBinary32": ("hex", 8), "HexBinary160": ("hex", 40), "mRIDType": ("mrid", 32),
}
LINK, LISTLINK = "@link", "@listlink"

# (element, type, required) in XSD sequence order; "@Name" = nested complex type; LINK/LISTLINK = Link/ListLink (href attribute).
SCHEMA: dict[str, list[tuple[str, str, bool]]] = {
    "ActivePower": [("multiplier", "Int8", True), ("value", "Int16", True)],
    "ReactivePower": [("multiplier", "Int8", True), ("value", "Int16", True)],
    "WattHour": [("multiplier", "Int8", True), ("value", "Int16", True)],
    "DateTimeInterval": [("duration", "UInt32", True), ("start", "TimeType", True)],
    "EventStatus": [("currentStatus", "UInt8", True), ("dateTime", "TimeType", True), ("potentiallySuperseded", "boolean", True),
                    ("potentiallySupersededTime", "TimeType", False), ("reason", "String192", False)],
    "DERControlBase": [("opModConnect", "boolean", False), ("opModEnergize", "boolean", False), ("opModFixedW", "SignedPerCent", False),
                       ("opModMaxLimW", "PerCent", False), ("opModTargetVar", "@ReactivePower", False), ("opModTargetW", "@ActivePower", False),
                       ("rampTms", "UInt16", False)],
    "DERControl": [("mRID", "mRIDType", True), ("description", "String32", False), ("version", "UInt16", False), ("creationTime", "TimeType", True),
                   ("EventStatus", "@EventStatus", True), ("interval", "@DateTimeInterval", True), ("randomizeDuration", "Int16", False),
                   ("randomizeStart", "Int16", False), ("primacy", "UInt8", False), ("DERControlBase", "@DERControlBase", True),
                   ("deviceCategory", "HexBinary32", False)],
    "DefaultDERControl": [("mRID", "mRIDType", True), ("description", "String32", False), ("version", "UInt16", False),
                          ("DERControlBase", "@DERControlBase", True), ("setGradW", "UInt16", False)],
    "DERProgram": [("mRID", "mRIDType", True), ("description", "String32", False), ("version", "UInt16", False),
                   ("ActiveDERControlListLink", LISTLINK, False), ("DefaultDERControlLink", LINK, False), ("DERControlListLink", LISTLINK, False),
                   ("primacy", "UInt8", True)],
    "ConnectStatus": [("dateTime", "TimeType", True), ("value", "HexBinary8", True)],
    "OperationalModeStatus": [("dateTime", "TimeType", True), ("value", "UInt8", True)],
    "StateOfChargeStatus": [("dateTime", "TimeType", True), ("value", "PerCent", True)],
    "DERStatus": [("genConnectStatus", "@ConnectStatus", False), ("operationalModeStatus", "@OperationalModeStatus", False),
                  ("readingTime", "TimeType", True), ("stateOfChargeStatus", "@StateOfChargeStatus", False),
                  ("storConnectStatus", "@ConnectStatus", False)],
    "DERSettings": [("setGradW", "UInt16", True), ("setMaxChargeRateW", "@ActivePower", False), ("setMaxDischargeRateW", "@ActivePower", False),
                    ("setMaxW", "@ActivePower", True), ("setMaxWh", "@WattHour", False), ("updatedTime", "TimeType", True)],
    "DERAvailability": [("availabilityDuration", "UInt32", False), ("maxChargeDuration", "UInt32", False), ("readingTime", "TimeType", True),
                        ("reserveChargePercent", "PerCent", False), ("reservePercent", "PerCent", False), ("statWAvail", "@ActivePower", False)],
    "DERCapability": [("modesSupported", "HexBinary32", True), ("rtgMaxChargeRateW", "@ActivePower", False),
                      ("rtgMaxDischargeRateW", "@ActivePower", False), ("rtgMaxW", "@ActivePower", True), ("rtgMaxWh", "@WattHour", False),
                      ("type", "UInt8", True)],
    "EndDevice": [("DERListLink", LISTLINK, False), ("deviceCategory", "HexBinary32", False), ("lFDI", "HexBinary160", False),
                  ("sFDI", "SFDIType", True), ("changedTime", "TimeType", True), ("enabled", "boolean", False),
                  ("FunctionSetAssignmentsListLink", LISTLINK, False), ("RegistrationLink", LINK, False)],
    "Registration": [("dateTimeRegistered", "TimeType", True), ("pIN", "PINType", True)],
    "FunctionSetAssignments": [("DERProgramListLink", LISTLINK, False), ("TimeLink", LINK, False), ("mRID", "mRIDType", True),
                               ("description", "String32", False), ("version", "UInt16", False)],
    "Time": [("currentTime", "TimeType", True), ("dstEndTime", "TimeType", True), ("dstOffset", "Int32", True), ("dstStartTime", "TimeType", True),
             ("localTime", "TimeType", False), ("quality", "UInt8", True), ("tzOffset", "Int32", True)],
    "DeviceCapability": [("DERProgramListLink", LISTLINK, False), ("TimeLink", LINK, False), ("EndDeviceListLink", LISTLINK, False),
                         ("MirrorUsagePointListLink", LISTLINK, False), ("SelfDeviceLink", LINK, False)],
    "Response": [("createdDateTime", "TimeType", False), ("endDeviceLFDI", "HexBinary160", True), ("status", "UInt8", False),
                 ("subject", "mRIDType", True)],
}
EXTENSIONS = {("DERControl", "primacy")}            # GRID-OS profile only; rejected / omitted in strict mode
_HEX = re.compile(r"^[0-9A-Fa-f]*$")


def _check_scalar(typ: str, text: str | None, where: str, strict: bool):
    if text is None:
        raise SchemaError(f"{where}: empty")
    spec = SCALAR[typ]
    t = text.strip()
    if spec[0] == "int":
        if not re.fullmatch(r"[+-]?\d+", t):
            raise SchemaError(f"{where}: '{t}' is not an integer")
        v = int(t)
        if not spec[1] <= v <= spec[2]:
            raise SchemaError(f"{where}: {v} outside {typ} range")
        if typ == "SFDIType" and not check_digit_ok(v):
            raise SchemaError(f"{where}: SFDI check digit wrong")
        if typ == "PINType" and not check_digit_ok(v):
            raise SchemaError(f"{where}: PIN check digit wrong")
        return v
    if spec[0] == "bool":
        if t not in ("true", "false", "1", "0"):
            raise SchemaError(f"{where}: '{t}' is not a boolean")
        return t in ("true", "1")
    if spec[0] == "str":
        if len(t.encode("utf-8")) > spec[1]:
            raise SchemaError(f"{where}: longer than {spec[1]} bytes")
        return t
    if spec[0] == "hex":
        if not _HEX.match(t) or len(t) == 0 or len(t) > spec[1] or len(t) % 2:
            raise SchemaError(f"{where}: '{t}' is not {typ}")
        return t.upper()
    # mRID: 128-bit hex in the standard; short printable ids allowed in the GRID-OS profile
    if strict and (len(t) != 32 or not _HEX.match(t)):
        raise SchemaError(f"{where}: mRID must be 32 hex digits in strict mode")
    if not 0 < len(t) <= 32:
        raise SchemaError(f"{where}: bad mRID")
    return t


def validate(elem, kind: str | None = None, strict: bool = False, _path: str = "") -> None:
    """Raise SchemaError unless ``elem`` matches SCHEMA[kind] (namespace, sequence order, required, types, ranges)."""
    if not elem.tag.startswith("{" + NS + "}"):
        raise SchemaError("wrong or missing 2030.5 namespace")
    kind = kind or local(elem.tag)
    if kind not in SCHEMA:
        raise SchemaError(f"no schema for {kind}")
    spec = SCHEMA[kind]
    names = [s[0] for s in spec]
    pos = -1
    seen = set()
    where = _path or kind
    for child in elem:
        if not child.tag.startswith("{" + NS + "}"):
            raise SchemaError(f"{where}: foreign element {child.tag}")
        name = local(child.tag)
        if name not in names:
            raise SchemaError(f"{where}: unexpected element {name}")
        if strict and (kind, name) in EXTENSIONS:
            raise SchemaError(f"{where}: {name} is a GRID-OS extension (not allowed in strict mode)")
        i = names.index(name)
        if i <= pos:
            raise SchemaError(f"{where}: {name} out of schema order or repeated")
        pos = i
        seen.add(name)
        typ = spec[i][1]
        if typ in (LINK, LISTLINK):
            if not child.get("href", "").startswith("/"):
                raise SchemaError(f"{where}/{name}: link without href")
        elif typ.startswith("@"):
            validate(child, typ[1:], strict, f"{where}/{name}")
        else:
            if len(child):
                raise SchemaError(f"{where}/{name}: simple type has children")
            _check_scalar(typ, child.text, f"{where}/{name}", strict)
    missing = [s[0] for s in spec if s[2] and s[0] not in seen]
    if missing:
        raise SchemaError(f"{where}: missing required {missing}")


def decode(elem, kind: str | None = None, strict: bool = False) -> dict:
    """Validate, then return {element: python value | nested dict | href}."""
    validate(elem, kind, strict)
    kind = kind or local(elem.tag)
    return _decode(elem, kind, strict)


def _decode(elem, kind: str, strict: bool) -> dict:
    spec = {s[0]: s[1] for s in SCHEMA[kind]}
    out: dict = {}
    for child in elem:
        name = local(child.tag)
        typ = spec[name]
        if typ in (LINK, LISTLINK):
            out[name] = child.get("href")
        elif typ.startswith("@"):
            out[name] = _decode(child, typ[1:], strict)
        else:
            out[name] = _check_scalar(typ, child.text, name, strict)
    return out


def encode(kind: str, data: dict, *, root: bool = True, parent=None, tag: str | None = None, strict: bool = False, **attrs):
    """Build the element for ``kind`` from a dict, emitting children in schema order (unknown keys raise)."""
    spec = SCHEMA[kind]
    unknown = set(data) - {s[0] for s in spec}
    if unknown:
        raise SchemaError(f"{kind}: unknown fields {sorted(unknown)}")
    e = _root(tag or kind, **attrs) if root else _el(parent, tag or kind, **attrs)
    for name, typ, _req in spec:
        if name not in data or data[name] is None or (strict and (kind, name) in EXTENSIONS):
            continue
        v = data[name]
        if typ in (LINK, LISTLINK):
            href, extra = (v, {}) if isinstance(v, str) else (v[0], v[1])
            _el(e, name, href=href, **extra)
        elif typ.startswith("@"):
            encode(typ[1:], v, root=False, parent=e, tag=name, strict=strict)
        else:
            _el(e, name, str(v).lower() if isinstance(v, bool) else v)
    if root:
        validate(e, kind, strict)
    return e


def power(watts: float, kind: str = "ActivePower") -> dict:
    """W -> {multiplier, value} with value in Int16 (smallest non-negative power of ten that fits; relative error <= 1/65534)."""
    m = 0
    while abs(round(watts / 10 ** m)) > 32767:
        m += 1
        if m > 127:
            raise SchemaError("power out of range")
    return {"multiplier": m, "value": int(round(watts / 10 ** m))}


def watts(p: dict) -> float:
    return p["value"] * 10.0 ** p["multiplier"]


# ======================================================================================================== device identity
def check_digit(number_without: int) -> int:
    """2030.5 check digit: the digit that makes the sum of all decimal digits a multiple of 10."""
    return (10 - sum(map(int, str(number_without))) % 10) % 10


def check_digit_ok(value: int) -> bool:
    return sum(map(int, str(value))) % 10 == 0


def lfdi_from_cert(cert_der: bytes) -> str:
    """Long-form device identifier: first 160 bits of SHA-256(certificate DER), 40 upper-case hex digits."""
    return hashlib.sha256(cert_der).hexdigest()[:40].upper()


def sfdi_from_lfdi(lfdi: str) -> int:
    """Short-form device identifier: first 36 bits of the LFDI as a decimal number, followed by its check digit."""
    if len(lfdi) != 40 or not _HEX.match(lfdi):
        raise ValueError("LFDI must be 40 hex digits")
    base = int(lfdi[:9], 16)
    return base * 10 + check_digit(base)


def make_pin(five_digits: int) -> int:
    """Registration PIN: 5 digits + check digit."""
    if not 0 <= five_digits <= 99999:
        raise ValueError("PIN base must be 0..99999")
    return five_digits * 10 + check_digit(five_digits)


# ======================================================================================================== DER events
@dataclass
class DerControl:
    mrid: str
    start: int
    duration_s: int
    primacy: int = 89                            # lower = higher priority; equals the owning DERProgram's primacy
    creation: int = 0
    op_mod_connect: bool | None = None
    op_mod_energize: bool | None = None
    fixed_w_pct100: int | None = None            # opModFixedW, signed 0.01 %  (+ discharge/generation, - charge, of setMaxW)
    max_lim_w_pct100: int | None = None          # opModMaxLimW, 0..10000 (0.01 %)
    target_w: tuple | None = None                # opModTargetW (multiplier, value)
    cancelled: bool = False
    description: str = ""
    ramp_tms: int | None = None                  # rampTms, hundredths of a second
    program: int = 0                             # index of the owning DERProgram (/derp/{program})

    def status(self, now: int, active_ids: set) -> int:
        if self.cancelled:
            return CANCELLED
        if now < self.start:
            return SCHEDULED
        if now >= self.start + self.duration_s:
            return ACTIVE if self.mrid in active_ids else SCHEDULED
        return ACTIVE if self.mrid in active_ids else SUPERSEDED

    def base(self) -> dict:
        return {"opModConnect": self.op_mod_connect, "opModEnergize": self.op_mod_energize, "opModFixedW": self.fixed_w_pct100,
                "opModMaxLimW": self.max_lim_w_pct100, "rampTms": self.ramp_tms,
                "opModTargetW": None if self.target_w is None else {"multiplier": self.target_w[0], "value": self.target_w[1]}}

    def as_dict(self, now: int, active_ids: set) -> dict:
        return {"mRID": self.mrid, "description": (self.description or self.mrid)[:32], "creationTime": self.creation,
                "EventStatus": {"currentStatus": self.status(now, active_ids), "dateTime": now, "potentiallySuperseded": False},
                "interval": {"duration": self.duration_s, "start": self.start}, "primacy": self.primacy, "DERControlBase": self.base()}

    def to_xml(self, parent, now: int, active_ids: set, strict: bool = False):
        return encode("DERControl", self.as_dict(now, active_ids), root=False, parent=parent, strict=strict,
                      href=f"/derp/{self.program}/derc/{self.mrid}")


@dataclass
class DerProgram:
    mrid: str
    primacy: int
    description: str = ""


@dataclass
class EndDeviceRecord:
    lfdi: str
    sfdi: int
    changed: int
    registered: int | None = None
    pin: int | None = None
    fsa: list = field(default_factory=list)
    ders: dict = field(default_factory=dict)
    derg: dict = field(default_factory=dict)
    dera: dict = field(default_factory=dict)
    dercap: dict = field(default_factory=dict)


@dataclass
class FunctionSetAssignment:
    mrid: str
    description: str
    programs: list


_DER_RES = {"ders": "DERStatus", "derg": "DERSettings", "dera": "DERAvailability", "dercap": "DERCapability"}
_AGGREGATOR_LFDI = lfdi_from_cert(b"GRID-OS built-in aggregator device")


def _flatten(kind: str, data: dict) -> dict:
    """DER resource dict -> flat {name: number}: status values unwrapped, ActivePower/WattHour converted to W / Wh."""
    out = {}
    for k, v in data.items():
        if isinstance(v, dict) and "multiplier" in v:
            out[k] = int(round(watts(v)))
        elif isinstance(v, dict) and "value" in v:
            out[k] = int(v["value"], 16) if isinstance(v["value"], str) else v["value"]
        else:
            out[k] = v
    return out


def _unflatten(kind: str, flat: dict, now: int) -> dict:
    spec = {s[0]: s[1] for s in SCHEMA[kind]}
    out = {}
    for k, v in flat.items():
        typ = spec.get(k)
        if typ in ("@ActivePower", "@ReactivePower", "@WattHour"):
            out[k] = power(v)
        elif typ == "@ConnectStatus":
            out[k] = {"dateTime": now, "value": f"{int(v) & 0xFF:02X}"}
        elif typ in ("@OperationalModeStatus", "@StateOfChargeStatus"):
            out[k] = {"dateTime": now, "value": int(v)}
        elif typ is not None:
            out[k] = v
    return out


# ======================================================================================================== server
class Sep2Server:
    def __init__(self, port: int = 0, clock=time.time, host: str = "127.0.0.1", exi_codec=None, strict: bool = False):
        self.clock = clock
        self.strict = strict                 # serve the strict 2030.5 shape (no GRID-OS extension elements)
        self.exi_codec = exi_codec           # object with encode(xml: bytes) -> bytes and decode(exi: bytes) -> bytes, or None
        self.controls: list[DerControl] = []
        self.programs: list[DerProgram] = [DerProgram("PRG0", 89, "GRID-OS program")]
        self.default = DerControl("default", 0, 0, 255, fixed_w_pct100=0)
        self.devices: list[EndDeviceRecord] = [EndDeviceRecord(_AGGREGATOR_LFDI, sfdi_from_lfdi(_AGGREGATOR_LFDI), int(clock()))]
        self.fsas: list[FunctionSetAssignment] = [FunctionSetAssignment("FSA0", "default function set", [0])]
        self.devices[0].fsa = [0]
        self.provisioned: dict[str, int] = {}          # LFDI -> PIN, entered out of band by the installer / operator
        self.responses: list[dict] = []
        self.usage_points: dict = {}
        self.readings: dict = {}
        self.lock = threading.RLock()
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code: int, body: bytes = b"", loc: str | None = None, media: str = MEDIA):
                self.send_response(code)
                if body:
                    self.send_header("Content-Type", media)
                if loc:
                    self.send_header("Location", loc)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _wants_exi(self) -> bool | None:
                acc = self.headers.get("Accept", "") or ""
                if MEDIA_EXI in acc and MEDIA not in acc:
                    return True
                return False

            def do_GET(self):
                code, body = outer.get(self.path)
                if code == 200 and self._wants_exi():
                    if outer.exi_codec is None:
                        return self._send(406)
                    return self._send(200, outer.exi_codec.encode(body), media=MEDIA_EXI)
                self._send(code, body)

            def _body(self) -> bytes | None:
                n = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(min(n, 1 << 20))
                if (self.headers.get("Content-Type", "") or "").startswith(MEDIA_EXI):
                    if outer.exi_codec is None:
                        return None
                    try:
                        return outer.exi_codec.decode(raw)
                    except Exception:           # a codec error is a bad request, never a crash
                        return b""
                return raw

            def do_PUT(self):
                body = self._body()
                if body is None:
                    return self._send(415)
                code, loc = outer.put(self.path, body)
                self._send(code)

            def do_POST(self):
                body = self._body()
                if body is None:
                    return self._send(415)
                code, loc = outer.post(self.path, body)
                self._send(code, loc=loc)

        self.httpd = ThreadingHTTPServer((host, port), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start(); return self

    def stop(self):
        self.httpd.shutdown(); self.httpd.server_close()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # backward-compatible views of the built-in device's DER resources
    der_status = property(lambda self: self.devices[0].ders)
    der_settings = property(lambda self: self.devices[0].derg)
    der_availability = property(lambda self: self.devices[0].dera)

    # ---- program / registration logic ----------------------------------------------------------------------------
    def add_program(self, mrid: str, primacy: int, description: str = "") -> int:
        with self.lock:
            self.programs.append(DerProgram(mrid, primacy, description))
            return len(self.programs) - 1

    def add_fsa(self, mrid: str, programs: list[int], description: str = "") -> int:
        with self.lock:
            if any(not 0 <= p < len(self.programs) for p in programs):
                raise ValueError("unknown DER program")
            self.fsas.append(FunctionSetAssignment(mrid, description or mrid, list(programs)))
            return len(self.fsas) - 1

    def provision(self, lfdi: str, pin: int, fsa: list[int] | None = None) -> None:
        """Out-of-band registration: this LFDI may register and will be shown this PIN (and these function-set assignments)."""
        if not check_digit_ok(pin) or not 0 <= pin <= 999999:
            raise ValueError("PIN must be 6 digits with a valid check digit (see make_pin)")
        with self.lock:
            self.provisioned[lfdi.upper()] = pin
            self._fsa_for = getattr(self, "_fsa_for", {})
            self._fsa_for[lfdi.upper()] = list(fsa if fsa is not None else [0])

    def assign(self, device: int, fsa: int) -> None:
        with self.lock:
            if fsa not in self.devices[device].fsa:
                self.devices[device].fsa.append(fsa)

    def add_control(self, c: DerControl) -> None:
        with self.lock:
            if not 0 <= c.program < len(self.programs):
                raise ValueError("unknown DER program")
            c.creation = c.creation or int(self.clock())
            if c.program != 0:
                c.primacy = self.programs[c.program].primacy
            self.controls.append(c)

    def cancel(self, mrid: str) -> bool:
        with self.lock:
            for c in self.controls:
                if c.mrid == mrid:
                    c.cancelled = True
                    return True
        return False

    def active_ids(self, now: int) -> set:
        live = [c for c in self.controls if not c.cancelled and c.start <= now < c.start + c.duration_s]
        if not live:
            return set()
        best = min(live, key=lambda c: (c.primacy, -c.creation))
        return {best.mrid}

    def active_control(self, now: int | None = None) -> DerControl | None:
        now = int(self.clock()) if now is None else now
        with self.lock:
            ids = self.active_ids(now)
            return next((c for c in self.controls if c.mrid in ids), None)

    # ---- HTTP handlers ---------------------------------------------------------------------------------------------
    def _program_doc(self, p: int, parent=None):
        pr = self.programs[p]
        n = sum(1 for c in self.controls if c.program == p)
        data = {"mRID": pr.mrid, "description": (pr.description or pr.mrid)[:32], "ActiveDERControlListLink": (f"/derp/{p}/actderc", {"all": 1}),
                "DefaultDERControlLink": f"/derp/{p}/dderc", "DERControlListLink": (f"/derp/{p}/derc", {"all": n}), "primacy": pr.primacy}
        if parent is None:
            return encode("DERProgram", data, strict=self.strict, href=f"/derp/{p}")
        return encode("DERProgram", data, root=False, parent=parent, strict=self.strict, href=f"/derp/{p}")

    def _program_list(self, href: str, idx: list[int]) -> bytes:
        r = _root("DERProgramList", href=href, all=len(idx), results=len(idx))
        for p in idx:
            self._program_doc(p, r)
        return to_xml(r)

    def _end_device(self, i: int, parent=None):
        d = self.devices[i]
        data = {"DERListLink": (f"/edev/{i}/der", {"all": 1}), "lFDI": d.lfdi, "sFDI": d.sfdi, "changedTime": d.changed, "enabled": True,
                "FunctionSetAssignmentsListLink": (f"/edev/{i}/fsa", {"all": len(d.fsa)})}
        if d.registered is not None:
            data["RegistrationLink"] = f"/edev/{i}/rg"
        if parent is None:
            return encode("EndDevice", data, href=f"/edev/{i}")
        return encode("EndDevice", data, root=False, parent=parent, href=f"/edev/{i}")

    def get(self, path: str) -> tuple[int, bytes]:
        try:
            with self.lock:
                return self._get(path.split("?")[0].rstrip("/") or "/", int(self.clock()))
        except (SchemaError, ValueError, IndexError, KeyError):
            return 404, b""

    def _get(self, path: str, now: int) -> tuple[int, bytes]:
        parts = path.strip("/").split("/")
        if path == "/dcap":
            return 200, to_xml(encode("DeviceCapability", {"DERProgramListLink": ("/derp", {"all": len(self.programs)}), "TimeLink": "/tm",
                                                           "EndDeviceListLink": ("/edev", {"all": len(self.devices)}),
                                                           "MirrorUsagePointListLink": ("/mup", {"all": len(self.usage_points)})}, href="/dcap"))
        if path == "/tm":
            return 200, to_xml(encode("Time", {"currentTime": now, "dstEndTime": 0, "dstOffset": 0, "dstStartTime": 0, "quality": 7, "tzOffset": 0},
                                      href="/tm"))
        if path == "/edev":
            r = _root("EndDeviceList", href="/edev", all=len(self.devices), results=len(self.devices))
            for i in range(len(self.devices)):
                self._end_device(i, r)
            return 200, to_xml(r)
        if parts[0] == "edev" and len(parts) >= 2:
            i = int(parts[1])
            d = self.devices[i]
            rest = parts[2:]
            if not rest:
                return 200, to_xml(self._end_device(i))
            if rest == ["rg"] and d.registered is not None:
                return 200, to_xml(encode("Registration", {"dateTimeRegistered": d.registered, "pIN": d.pin}, href=f"/edev/{i}/rg"))
            if rest == ["fsa"]:
                r = _root("FunctionSetAssignmentsList", href=path, all=len(d.fsa), results=len(d.fsa))
                for k in d.fsa:
                    f = self.fsas[k]
                    encode("FunctionSetAssignments", {"DERProgramListLink": (f"/fsa/{k}/derp", {"all": len(f.programs)}), "TimeLink": "/tm",
                                                      "mRID": f.mrid, "description": f.description[:32]},
                           root=False, parent=r, strict=self.strict, href=f"/fsa/{k}")
                return 200, to_xml(r)
            if rest == ["der"]:
                r = _root("DERList", href=path, all=1, results=1)
                der = _el(r, "DER", href=f"/edev/{i}/der/0")
                _el(der, "DERCapabilityLink", href=f"/edev/{i}/der/0/dercap")
                _el(der, "DERSettingsLink", href=f"/edev/{i}/der/0/derg")
                _el(der, "DERStatusLink", href=f"/edev/{i}/der/0/ders")
                _el(der, "DERAvailabilityLink", href=f"/edev/{i}/der/0/dera")
                first = self.fsas[d.fsa[0]].programs[0] if d.fsa and self.fsas[d.fsa[0]].programs else 0
                _el(der, "CurrentDERProgramLink", href=f"/derp/{first}")
                return 200, to_xml(r)
            if len(rest) == 3 and rest[:2] == ["der", "0"] and rest[2] in _DER_RES:
                store = getattr(d, rest[2])
                if not store:
                    return 404, b""
                kind = _DER_RES[rest[2]]
                return 200, to_xml(encode(kind, _unflatten(kind, store, now), href=path))
            return 404, b""
        if parts[0] == "fsa" and len(parts) >= 2:
            k = int(parts[1])
            f = self.fsas[k]
            if len(parts) == 2:
                return 200, to_xml(encode("FunctionSetAssignments", {"DERProgramListLink": (f"/fsa/{k}/derp", {"all": len(f.programs)}),
                                                                     "TimeLink": "/tm", "mRID": f.mrid, "description": f.description[:32]},
                                          strict=self.strict, href=path))
            if parts[2:] == ["derp"]:
                return 200, self._program_list(path, sorted(f.programs, key=lambda p: self.programs[p].primacy))
            return 404, b""
        if path == "/derp":
            return 200, self._program_list("/derp", list(range(len(self.programs))))
        if parts[0] == "derp" and len(parts) >= 2:
            p = int(parts[1])
            self.programs[p]                                       # IndexError -> 404
            rest = parts[2:]
            if not rest:
                return 200, to_xml(self._program_doc(p))
            if rest in (["derc"], ["actderc"]):
                ids = self.active_ids(now)
                mine = [c for c in self.controls if c.program == p]
                if rest == ["actderc"]:
                    mine = [c for c in mine if c.mrid in ids]
                tag = "DERControlList" if rest == ["derc"] else "ActiveDERControlList"
                r = _root(tag, href=path, all=len(mine), results=len(mine))
                for c in sorted(mine, key=lambda c: c.start):
                    c.to_xml(r, now, ids, strict=self.strict)
                return 200, to_xml(r)
            if rest == ["dderc"]:
                return 200, to_xml(encode("DefaultDERControl", {"mRID": "DEF" if p == 0 else f"DEF{p}", "DERControlBase": self.default.base()},
                                          strict=self.strict, href=path))
            return 404, b""
        if path == "/mup":
            r = _root("MirrorUsagePointList", href="/mup", all=len(self.usage_points), results=len(self.usage_points))
            for i, m in self.usage_points.items():
                e = _el(r, "MirrorUsagePoint", href=f"/mup/{i}"); _el(e, "mRID", m)
            return 200, to_xml(r)
        return 404, b""

    def _parse(self, body: bytes):
        try:
            root = ET.fromstring(body)
        except (ET.ParseError, ValueError, TypeError):
            return None
        if root.tag.startswith("{") and not root.tag.startswith("{" + NS + "}"):
            return None
        return root

    def put(self, path: str, body: bytes) -> tuple[int, None]:
        m = re.fullmatch(r"/edev/(\d+)/der/0/(ders|derg|dera|dercap)", path.split("?")[0].rstrip("/"))
        if m is None:
            return 404, None
        root = self._parse(body)
        if root is None:
            return 400, None
        kind = _DER_RES[m.group(2)]
        if root.tag != q(kind):
            return 400, None
        try:
            data = _flatten(kind, decode(root, kind))
        except (SchemaError, ValueError):
            return 400, None
        with self.lock:
            i = int(m.group(1))
            if i >= len(self.devices):
                return 404, None
            getattr(self.devices[i], m.group(2)).update(data)
        return 204, None

    def post(self, path: str, body: bytes) -> tuple[int, str | None]:
        try:
            return self._post(path, body)
        except (SchemaError, ValueError, TypeError):
            return 400, None

    def _post(self, path: str, body: bytes) -> tuple[int, str | None]:
        root = self._parse(body)
        if root is None:
            return 400, None
        path = path.split("?")[0].rstrip("/")
        with self.lock:
            if path == "/edev" and root.tag == q("EndDevice"):
                return self._register(root)
            if path == "/rsp" and root.tag == q("Response"):
                try:
                    r = decode(root, "Response")
                except SchemaError:
                    return 400, None
                if not any(c.mrid == r["subject"] for c in self.controls):
                    return 404, None
                r.setdefault("createdDateTime", int(self.clock()))
                self.responses.append(r)
                return 201, f"/rsp/{len(self.responses) - 1}"
            if path == "/mup" and root.tag == q("MirrorUsagePoint"):
                mrid = root.findtext(q("mRID"))
                if not mrid:
                    return 400, None
                idx = len(self.usage_points)
                self.usage_points[idx] = mrid; self.readings[mrid] = []
                return 201, f"/mup/{idx}"
            if path.startswith("/mup/") and root.tag == q("MirrorMeterReading"):
                try:
                    idx = int(path.split("/")[2]); mrid = self.usage_points[idx]
                except (ValueError, KeyError, IndexError):
                    return 404, None
                for r in root.iter(q("Reading")):
                    v, t = r.findtext(q("value")), r.findtext(f"{q('timePeriod')}/{q('start')}") or r.findtext(q("localID"))
                    if v is None:
                        return 400, None
                    try:
                        self.readings[mrid].append((int(t) if t else int(self.clock()), int(v)))
                    except ValueError:
                        return 400, None
                return 204, None
        return 404, None

    def _register(self, root) -> tuple[int, str | None]:
        try:
            d = decode(root, "EndDevice")
        except SchemaError:
            return 400, None
        lfdi = d.get("lFDI")
        if lfdi is None or sfdi_from_lfdi(lfdi) != d["sFDI"]:
            return 400, None                                        # sFDI must be derived from the lFDI
        if lfdi not in self.provisioned:
            return 403, None                                        # not provisioned out of band: refuse, never auto-trust
        for i, dev in enumerate(self.devices):
            if dev.lfdi == lfdi:                                    # re-registration (e.g. after a reboot): same resource
                dev.changed = d["changedTime"]
                return 201, f"/edev/{i}"
        rec = EndDeviceRecord(lfdi, d["sFDI"], d["changedTime"], int(self.clock()), self.provisioned[lfdi],
                              list(getattr(self, "_fsa_for", {}).get(lfdi, [0])))
        self.devices.append(rec)
        return 201, f"/edev/{len(self.devices) - 1}"


# ======================================================================================================== client
class RegistrationError(RuntimeError):
    pass


class Sep2Client:
    def __init__(self, base: str, timeout: float = 5.0, exi_codec=None):
        self.base, self.timeout, self.exi_codec = base, timeout, exi_codec
        self.edev = "/edev/0"                          # the device this client speaks for (set by register())
        self.lfdi = _AGGREGATOR_LFDI

    def _req(self, method: str, path: str, body: bytes | None = None, exi: bool = False):
        media = MEDIA_EXI if exi else MEDIA
        if exi and body is not None:
            body = self.exi_codec.encode(body)
        rq = urlreq.Request(self.base + path, data=body, method=method, headers={"Content-Type": media, "Accept": media})
        try:
            with urlreq.urlopen(rq, timeout=self.timeout) as r:
                data = r.read()
                if exi and data:
                    data = self.exi_codec.decode(data)
                return r.status, data, r.headers
        except HTTPError as e:
            return e.code, e.read(), e.headers

    def get_xml(self, path: str, exi: bool = False):
        code, body, _ = self._req("GET", path, exi=exi)
        if code != 200:
            raise IOError(f"GET {path} -> {code}")
        return ET.fromstring(body)

    def get(self, path: str, kind: str | None = None, strict: bool = False) -> dict:
        """GET a resource and return it schema-decoded (raises SchemaError on a malformed document)."""
        return decode(self.get_xml(path), kind, strict)

    # ---- DER events --------------------------------------------------------------------------------------------------
    @staticmethod
    def _control(c, program_primacy: int | None = None) -> dict:
        b = c.find(q("DERControlBase"))
        g = lambda t: (b.findtext(q(t)) if b is not None else None)
        tw = b.find(q("opModTargetW")) if b is not None else None
        pr = c.findtext(q("primacy"))
        return {"mrid": c.findtext(q("mRID")), "href": c.get("href"), "status": int(c.findtext(f"{q('EventStatus')}/{q('currentStatus')}")),
                "start": int(c.findtext(f"{q('interval')}/{q('start')}")), "duration": int(c.findtext(f"{q('interval')}/{q('duration')}")),
                "primacy": int(pr) if pr is not None else (program_primacy if program_primacy is not None else 255),
                "connect": None if g("opModConnect") is None else g("opModConnect") == "true", "energize": None if g("opModEnergize") is None else g("opModEnergize") == "true",
                "fixed_w": None if g("opModFixedW") is None else int(g("opModFixedW")), "max_lim_w": None if g("opModMaxLimW") is None else int(g("opModMaxLimW")),
                "target_w": None if tw is None else int(tw.findtext(q("value"))) * 10 ** int(tw.findtext(q("multiplier")))}

    def controls(self, path: str = "/derp/0/derc", program_primacy: int | None = None) -> list[dict]:
        return [self._control(c, program_primacy) for c in self.get_xml(path).iter(q("DERControl"))]

    def active_control(self) -> dict | None:
        act = [c for c in self.controls() if c["status"] == ACTIVE]
        return min(act, key=lambda c: c["primacy"]) if act else None

    def respond(self, control: dict, status: int) -> int:
        """POST a DER event Response (received / started / completed / opted-out ...) for ``control``."""
        r = encode("Response", {"createdDateTime": None, "endDeviceLFDI": self.lfdi, "status": status, "subject": control["mrid"]})
        return self._req("POST", "/rsp", to_xml(r))[0]

    # ---- registration + function-set discovery ----------------------------------------------------------------------------
    def register(self, lfdi: str, expected_pin: int, changed_time: int | None = None) -> str:
        """POST our EndDevice, then read Registration and compare the PIN (2030.5: never trust a server whose PIN differs)."""
        lfdi = lfdi.upper()
        ed = encode("EndDevice", {"lFDI": lfdi, "sFDI": sfdi_from_lfdi(lfdi), "changedTime": int(changed_time if changed_time is not None else time.time())})
        code, _, h = self._req("POST", "/edev", to_xml(ed))
        if code != 201:
            raise RegistrationError(f"EndDevice POST refused ({code})")
        href = h.get("Location")
        dev = self.get(href, "EndDevice")
        if dev.get("lFDI") != lfdi or "RegistrationLink" not in dev:
            raise RegistrationError("server returned a different or unregistered EndDevice")
        reg = self.get(dev["RegistrationLink"], "Registration")
        if reg["pIN"] != expected_pin:
            raise RegistrationError("registration PIN mismatch: server is not the one we were provisioned for")
        self.edev, self.lfdi = href, lfdi
        return href

    def function_set_assignments(self) -> list[dict]:
        out = []
        for e in self.get_xml(f"{self.edev}/fsa").iter(q("FunctionSetAssignments")):
            d = _decode(e, "FunctionSetAssignments", False)
            d["href"] = e.get("href")
            out.append(d)
        return out

    def discover(self) -> dict:
        """dcap -> our EndDevice -> FunctionSetAssignments -> DERPrograms (by primacy) -> DERControls: everything the DER must follow."""
        self.get("/dcap", "DeviceCapability")
        programs = []
        for fsa in self.function_set_assignments():
            for p in self.get_xml(fsa["DERProgramListLink"]).iter(q("DERProgram")):
                d = _decode(p, "DERProgram", False)
                d["href"] = p.get("href")
                d["fsa"] = fsa["mRID"]
                d["controls"] = self.controls(d["DERControlListLink"], d["primacy"]) if "DERControlListLink" in d else []
                programs.append(d)
        programs.sort(key=lambda d: d["primacy"])
        live = [c for p in programs for c in p["controls"] if c["status"] == ACTIVE]
        return {"device": self.edev, "programs": programs, "active": min(live, key=lambda c: c["primacy"]) if live else None}

    # ---- DER resources ---------------------------------------------------------------------------------------------------
    def _der(self, res: str) -> str:
        return f"{self.edev}/der/0/{res}"

    def put_status(self, soc_pct: float, connected: bool = True, operational_mode: int = 2, reading_time: int | None = None) -> int:
        now = int(reading_time if reading_time is not None else time.time())
        r = encode("DERStatus", {"genConnectStatus": {"dateTime": now, "value": "01" if connected else "00"},
                                 "operationalModeStatus": {"dateTime": now, "value": operational_mode}, "readingTime": now,
                                 "stateOfChargeStatus": {"dateTime": now, "value": int(round(soc_pct * 100))}})
        return self._req("PUT", self._der("ders"), to_xml(r))[0]

    def put_settings(self, set_max_w: int, grad_w: int = 1000, max_charge_w: float | None = None, max_discharge_w: float | None = None,
                     max_wh: float | None = None, updated: int | None = None) -> int:
        r = encode("DERSettings", {"setGradW": grad_w, "setMaxChargeRateW": None if max_charge_w is None else power(max_charge_w),
                                   "setMaxDischargeRateW": None if max_discharge_w is None else power(max_discharge_w), "setMaxW": power(set_max_w),
                                   "setMaxWh": None if max_wh is None else power(max_wh, "WattHour"),
                                   "updatedTime": int(updated if updated is not None else time.time())})
        return self._req("PUT", self._der("derg"), to_xml(r))[0]

    def put_capability(self, rtg_max_w: float, rtg_max_wh: float | None = None, der_type: int = 83, modes: str = "00000001") -> int:
        """DERCapability; type 83 = combined PV + storage, 80 = storage (2030.5 DERType)."""
        r = encode("DERCapability", {"modesSupported": modes, "rtgMaxW": power(rtg_max_w),
                                     "rtgMaxWh": None if rtg_max_wh is None else power(rtg_max_wh, "WattHour"), "type": der_type})
        return self._req("PUT", self._der("dercap"), to_xml(r))[0]

    def put_availability(self, stat_w_avail: float, reading_time: int | None = None, reserve_pct: float | None = None) -> int:
        r = encode("DERAvailability", {"readingTime": int(reading_time if reading_time is not None else time.time()),
                                       "reservePercent": None if reserve_pct is None else int(round(reserve_pct * 100)), "statWAvail": power(stat_w_avail)})
        return self._req("PUT", self._der("dera"), to_xml(r))[0]

    def post_mup(self, mrid: str) -> str | None:
        r = _root("MirrorUsagePoint"); _el(r, "mRID", mrid)
        code, _, h = self._req("POST", "/mup", to_xml(r))
        return h.get("Location") if code == 201 else None

    def post_reading(self, loc: str, value: int, t: int) -> int:
        r = _root("MirrorMeterReading"); rd = _el(r, "Reading"); _el(rd, "value", value); tp = _el(rd, "timePeriod"); _el(tp, "start", t)
        return self._req("POST", loc, to_xml(r))[0]


@dataclass
class DerAdapter:
    """GRID-OS <-> 2030.5 for one storage/DER of nameplate `set_max_w_mw`: percent controls -> MW setpoint, SoC/connection -> DERStatus."""
    set_max_w_mw: float
    connected: bool = True

    def setpoint_mw(self, ctl: dict | None, default: float = 0.0) -> float:
        """+ = discharge / generation to the grid, - = charge."""
        if ctl is None:
            return default
        if ctl["connect"] is False or ctl["energize"] is False:
            self.connected = False
            return 0.0
        self.connected = True
        p = default
        if ctl["target_w"] is not None:
            p = ctl["target_w"] / 1e6
        if ctl["fixed_w"] is not None:
            p = self.set_max_w_mw * ctl["fixed_w"] / 10000.0
        if ctl["max_lim_w"] is not None:
            p = max(-self.set_max_w_mw * ctl["max_lim_w"] / 10000.0, min(self.set_max_w_mw * ctl["max_lim_w"] / 10000.0, p))
        return max(-self.set_max_w_mw, min(self.set_max_w_mw, p))
