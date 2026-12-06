"""Layer 1 — IEEE 2030.5 (SEP 2.0) DER adapter: a small server (utility/aggregator side), a client (DER/gateway side) and the mapping to GRID-OS setpoints.

Resources (XML, namespace urn:ieee:std:2030.5:ns, media type application/sep+xml): DeviceCapability /dcap, Time /tm, EndDeviceList /edev, DER list,
DERProgramList /derp, DERControlList /derp/0/derc, DefaultDERControl /derp/0/dderc, DERStatus (PUT), DERSettings (PUT), DERAvailability (PUT),
MirrorUsagePoint /mup (POST) and meter readings (POST). DERControl events carry interval, primacy, EventStatus and DERControlBase
(opModConnect, opModEnergize, opModFixedW [signed 0.01 %], opModMaxLimW [0.01 %], opModTargetW [ActivePower value x 10^multiplier]); the
server marks events scheduled / active / cancelled / superseded (lower primacy number wins; equal primacy: the newer event wins).
Implemented subset only: HTTP without TLS (the 2030.5 TLS 1.2 ECDHE-ECDSA-AES128-CCM8 mutual-certificate profile is NOT implemented),
no subscription/notification, no function-set-assignment negotiation, no randomisation, single DER program. Schema-shaped but not run through
the SunSpec/CSIP conformance suite; treat as an adapter prototype, not a certified implementation.
"""
from __future__ import annotations

import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import request as urlreq
from urllib.error import HTTPError

NS = "urn:ieee:std:2030.5:ns"
MEDIA = "application/sep+xml"
SCHEDULED, ACTIVE, CANCELLED, SUPERSEDED = 0, 1, 2, 4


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


@dataclass
class DerControl:
    mrid: str
    start: int
    duration_s: int
    primacy: int = 89                            # lower = higher priority (2030.5 'primacy')
    creation: int = 0
    op_mod_connect: bool | None = None
    op_mod_energize: bool | None = None
    fixed_w_pct100: int | None = None            # opModFixedW, signed 0.01 %  (+ discharge/generation, - charge, of setMaxW)
    max_lim_w_pct100: int | None = None          # opModMaxLimW, 0..10000 (0.01 %)
    target_w: tuple | None = None                # opModTargetW (multiplier, value)
    cancelled: bool = False
    description: str = ""

    def status(self, now: int, active_ids: set) -> int:
        if self.cancelled:
            return CANCELLED
        if now < self.start:
            return SCHEDULED
        if now >= self.start + self.duration_s:
            return ACTIVE if self.mrid in active_ids else SCHEDULED
        return ACTIVE if self.mrid in active_ids else SUPERSEDED

    def to_xml(self, parent, now: int, active_ids: set):
        e = _el(parent, "DERControl")
        _el(e, "mRID", self.mrid); _el(e, "description", self.description or self.mrid); _el(e, "creationTime", self.creation)
        st = _el(e, "EventStatus")
        _el(st, "currentStatus", self.status(now, active_ids)); _el(st, "dateTime", now); _el(st, "potentiallySuperseded", "false")
        iv = _el(e, "interval"); _el(iv, "duration", self.duration_s); _el(iv, "start", self.start)
        _el(e, "primacy", self.primacy)
        b = _el(e, "DERControlBase")
        if self.op_mod_connect is not None:
            _el(b, "opModConnect", str(self.op_mod_connect).lower())
        if self.op_mod_energize is not None:
            _el(b, "opModEnergize", str(self.op_mod_energize).lower())
        if self.fixed_w_pct100 is not None:
            _el(b, "opModFixedW", self.fixed_w_pct100)
        if self.max_lim_w_pct100 is not None:
            _el(b, "opModMaxLimW", self.max_lim_w_pct100)
        if self.target_w is not None:
            t = _el(b, "opModTargetW"); _el(t, "multiplier", self.target_w[0]); _el(t, "value", self.target_w[1])
        return e


class Sep2Server:
    def __init__(self, port: int = 0, clock=time.time, host: str = "127.0.0.1"):
        self.clock = clock
        self.controls: list[DerControl] = []
        self.default = DerControl("default", 0, 0, 255, fixed_w_pct100=0)
        self.der_status: dict = {}
        self.der_settings: dict = {}
        self.der_availability: dict = {}
        self.usage_points: dict = {}
        self.readings: dict = {}
        self.lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code: int, body: bytes = b"", loc: str | None = None):
                self.send_response(code)
                if body:
                    self.send_header("Content-Type", MEDIA)
                if loc:
                    self.send_header("Location", loc)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                code, body = outer.get(self.path)
                self._send(code, body)

            def _body(self) -> bytes:
                n = int(self.headers.get("Content-Length", "0") or 0)
                return self.rfile.read(min(n, 1 << 20))

            def do_PUT(self):
                code, loc = outer.put(self.path, self._body())
                self._send(code)

            def do_POST(self):
                code, loc = outer.post(self.path, self._body())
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

    # ---- program logic ---------------------------------------------------------------------------------------------
    def add_control(self, c: DerControl) -> None:
        with self.lock:
            c.creation = c.creation or int(self.clock())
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
    def get(self, path: str) -> tuple[int, bytes]:
        path = path.split("?")[0].rstrip("/") or "/"
        now = int(self.clock())
        with self.lock:
            if path == "/dcap":
                r = _root("DeviceCapability", href="/dcap")
                for tag, href in (("TimeLink", "/tm"), ("EndDeviceListLink", "/edev"), ("DERProgramListLink", "/derp"), ("MirrorUsagePointListLink", "/mup")):
                    _el(r, tag, href=href)
                return 200, to_xml(r)
            if path == "/tm":
                r = _root("Time", href="/tm"); _el(r, "currentTime", now); _el(r, "tzOffset", 0); _el(r, "quality", 7)
                return 200, to_xml(r)
            if path == "/edev":
                r = _root("EndDeviceList", href="/edev", all=1, results=1)
                e = _el(r, "EndDevice", href="/edev/0"); _el(e, "DERListLink", href="/edev/0/der", all=1); _el(e, "sFDI", "000000000001"); _el(e, "changedTime", now)
                return 200, to_xml(r)
            if path == "/edev/0/der":
                r = _root("DERList", href="/edev/0/der", all=1, results=1)
                d = _el(r, "DER", href="/edev/0/der/0")
                for tag, h in (("DERStatusLink", "ders"), ("DERSettingsLink", "derg"), ("DERAvailabilityLink", "dera"), ("CurrentDERProgramLink", None)):
                    _el(d, tag, href=("/derp/0" if h is None else f"/edev/0/der/0/{h}"))
                return 200, to_xml(r)
            if path in ("/edev/0/der/0/ders", "/edev/0/der/0/derg", "/edev/0/der/0/dera"):
                store = {"ders": self.der_status, "derg": self.der_settings, "dera": self.der_availability}[path.rsplit("/", 1)[1]]
                if not store:
                    return 404, b""
                tag = {"ders": "DERStatus", "derg": "DERSettings", "dera": "DERAvailability"}[path.rsplit("/", 1)[1]]
                r = _root(tag, href=path)
                for k, v in store.items():
                    e = _el(r, k); _el(e, "value", v)
                return 200, to_xml(r)
            if path == "/derp":
                r = _root("DERProgramList", href="/derp", all=1, results=1)
                p = _el(r, "DERProgram", href="/derp/0"); _el(p, "mRID", "PRG0"); _el(p, "description", "GRID-OS program"); _el(p, "primacy", 89)
                _el(p, "DefaultDERControlLink", href="/derp/0/dderc"); _el(p, "DERControlListLink", href="/derp/0/derc", all=len(self.controls))
                return 200, to_xml(r)
            if path == "/derp/0":
                r = _root("DERProgram", href="/derp/0"); _el(r, "mRID", "PRG0"); _el(r, "primacy", 89)
                _el(r, "DefaultDERControlLink", href="/derp/0/dderc"); _el(r, "DERControlListLink", href="/derp/0/derc", all=len(self.controls))
                return 200, to_xml(r)
            if path == "/derp/0/derc":
                ids = self.active_ids(now)
                r = _root("DERControlList", href="/derp/0/derc", all=len(self.controls), results=len(self.controls))
                for c in sorted(self.controls, key=lambda c: c.start):
                    c.to_xml(r, now, ids)
                return 200, to_xml(r)
            if path == "/derp/0/dderc":
                r = _root("DefaultDERControl", href="/derp/0/dderc"); _el(r, "mRID", "DEF"); b = _el(r, "DERControl"); _el(b, "opModFixedW", self.default.fixed_w_pct100 or 0)
                return 200, to_xml(r)
            if path == "/mup":
                r = _root("MirrorUsagePointList", href="/mup", all=len(self.usage_points), results=len(self.usage_points))
                for i, m in self.usage_points.items():
                    e = _el(r, "MirrorUsagePoint", href=f"/mup/{i}"); _el(e, "mRID", m)
                return 200, to_xml(r)
        return 404, b""

    def _parse(self, body: bytes):
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            return None
        if root.tag.startswith("{") and root.tag.split("}")[0][1:] != NS:
            return None
        return root

    def put(self, path: str, body: bytes) -> tuple[int, None]:
        root = self._parse(body)
        if root is None:
            return 400, None
        key = {"/edev/0/der/0/ders": "der_status", "/edev/0/der/0/derg": "der_settings", "/edev/0/der/0/dera": "der_availability"}.get(path.rstrip("/"))
        if key is None:
            return 404, None
        expect = {"der_status": "DERStatus", "der_settings": "DERSettings", "der_availability": "DERAvailability"}[key]
        if root.tag != q(expect):
            return 400, None
        data = {}
        for child in root:
            name = child.tag.split("}")[1]
            v = child.find(q("value"))
            if v is None or v.text is None:
                return 400, None
            try:
                data[name] = float(v.text) if "." in v.text else int(v.text)
            except ValueError:
                return 400, None
        with self.lock:
            getattr(self, key).update(data)
        return 204, None

    def post(self, path: str, body: bytes) -> tuple[int, str | None]:
        root = self._parse(body)
        if root is None:
            return 400, None
        path = path.rstrip("/")
        with self.lock:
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


class Sep2Client:
    def __init__(self, base: str, timeout: float = 5.0):
        self.base, self.timeout = base, timeout

    def _req(self, method: str, path: str, body: bytes | None = None):
        rq = urlreq.Request(self.base + path, data=body, method=method, headers={"Content-Type": MEDIA, "Accept": MEDIA})
        try:
            with urlreq.urlopen(rq, timeout=self.timeout) as r:
                return r.status, r.read(), r.headers
        except HTTPError as e:
            return e.code, e.read(), e.headers

    def get_xml(self, path: str):
        code, body, _ = self._req("GET", path)
        if code != 200:
            raise IOError(f"GET {path} -> {code}")
        return ET.fromstring(body)

    def controls(self) -> list[dict]:
        out = []
        for c in self.get_xml("/derp/0/derc").iter(q("DERControl")):
            b = c.find(q("DERControlBase"))
            g = lambda t: (b.findtext(q(t)) if b is not None else None)
            tw = b.find(q("opModTargetW")) if b is not None else None
            out.append({"mrid": c.findtext(q("mRID")), "status": int(c.findtext(f"{q('EventStatus')}/{q('currentStatus')}")), "start": int(c.findtext(f"{q('interval')}/{q('start')}")),
                        "duration": int(c.findtext(f"{q('interval')}/{q('duration')}")), "primacy": int(c.findtext(q("primacy"))),
                        "connect": None if g("opModConnect") is None else g("opModConnect") == "true", "energize": None if g("opModEnergize") is None else g("opModEnergize") == "true",
                        "fixed_w": None if g("opModFixedW") is None else int(g("opModFixedW")), "max_lim_w": None if g("opModMaxLimW") is None else int(g("opModMaxLimW")),
                        "target_w": None if tw is None else int(tw.findtext(q("value"))) * 10 ** int(tw.findtext(q("multiplier")))})
        return out

    def active_control(self) -> dict | None:
        act = [c for c in self.controls() if c["status"] == ACTIVE]
        return min(act, key=lambda c: c["primacy"]) if act else None

    def put_status(self, soc_pct: float, connected: bool = True, operational_mode: int = 2) -> int:
        r = _root("DERStatus"); e = _el(r, "stateOfChargeStatus"); _el(e, "value", int(round(soc_pct * 100)))
        e = _el(r, "operationalModeStatus"); _el(e, "value", operational_mode); e = _el(r, "genConnectStatus"); _el(e, "value", 1 if connected else 0)
        return self._req("PUT", "/edev/0/der/0/ders", to_xml(r))[0]

    def put_settings(self, set_max_w: int) -> int:
        r = _root("DERSettings"); e = _el(r, "setMaxW"); _el(e, "value", set_max_w)
        return self._req("PUT", "/edev/0/der/0/derg", to_xml(r))[0]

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
