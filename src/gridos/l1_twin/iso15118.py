"""Layer 1 - ISO 15118 smart charging and V2G (bidirectional) message layer: grid-side schedules, EV-side planning, the message set, V2GTP framing,
an SECC (charger) and an EVCC (vehicle) that run a whole session end to end.

In ISO 15118-2/-20 the charger sends the EV schedules of maximum power over time (SAScheduleTuple / PMaxSchedule); the EV answers with the charging
profile it will follow, which must stay within the schedule in every interval. Pieces:
* ``pmax_schedule_from_ocpp201`` / ``schedule_from_ocpp``: the grid operator's OCPP composite limit -> the schedule the car sees (OCPP 2.1
  ``dischargeLimit`` per period -> a negative lower bound, i.e. how much the car may export)
* ``ev_plan``: charge-only cheapest-first planner; ``bidirectional_plan``: V2G planner (linear program over charge/discharge power and SoC:
  buys cheap, sells into expensive intervals within the schedule, never below the EV's minimum SoC, reaches the departure target or reports the shortfall)
* ``validate_profile`` / ``validate_bidirectional_profile``: reject any entry outside the schedule (or after it ends)
* ``SequenceChecker``: allowed message order for an AC session (SessionSetup -> ServiceDiscovery -> PaymentServiceSelection -> [PaymentDetails] ->
  Authorization -> ChargeParameterDiscovery -> PowerDelivery(Start) -> ChargingStatus* -> PowerDelivery(Stop) -> SessionStop; Stop -> ChargeParameterDiscovery
  is the renegotiation loop)
* Messages: SessionSetup, ServiceDiscovery, PaymentServiceSelection, Authorization, ChargeParameterDiscovery (AC / AC_BPT parameters incl.
  EVMaximumDischargePower, SoC limits, SAScheduleList with PMax and discharge bound), PowerDelivery (ChargeProgress Start / Stop / Renegotiate +
  signed ChargingProfile), ChargingStatus (meter reading) and SessionStop, as V2G_Message XML in the ISO 15118-2 namespaces (MsgDef/MsgHeader/
  MsgBody/MsgDataTypes) with PhysicalValue (Multiplier, Unit, Value) quantities. Sign convention: + = energy into the EV, - = discharge to the grid.
* V2GTP (ISO 15118-2 §7.8): 8-byte header (version 0x01, inverse 0xFE, payload type, length) with validation, incremental parsing, size limit.
* ``Secc`` / ``Evcc``: a charger that answers every request (sequence, session id, schedule and profile checks, ISO response codes, metering of
  the applied profile) and a vehicle that discovers, plans, starts, follows, stops; run in memory or over TCP (``SeccTcpServer``).
Wire encoding: the bundled ``XmlCodec`` carries the XML under the manufacturer-specific V2GTP payload type 0xA000 (testing / simulation only).
An EXI codec (``encode(xml) -> bytes``, ``decode(bytes) -> xml``, payload type 0x8001, e.g. a wrapper around OpenV2G or EXIficient built from the
ISO schemas) plugs into the same ``codec`` slot; it is NOT bundled, so this is not a conformant wire stack on its own.
NOT implemented: EXI itself, TLS 1.2/1.3 and the PKI (Plug & Charge certificates, contract signatures), SDP (UDP discovery), DC (CableCheck/PreCharge/
CurrentDemand), the -20 dynamic-mode control loop and conformance testing (ISO 15118-4/-5). The parts here are the scheduling, message and
session logic that sits on top of those layers.
"""
from __future__ import annotations

import socket
import struct
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PMaxEntry:
    start_s: int
    duration_s: int
    p_max_w: float


def pmax_schedule_from_ocpp201(composite: dict) -> list[PMaxEntry]:
    per = composite["chargingSchedulePeriod"]; dur = composite["duration"]; out = []
    if composite["chargingRateUnit"] != "W":
        raise ValueError("convert the composite schedule to W first")
    for i, p in enumerate(per):
        end = per[i + 1]["startPeriod"] if i + 1 < len(per) else dur
        out.append(PMaxEntry(p["startPeriod"], end - p["startPeriod"], p["limit"]))
    return out


def _pmax_at(sch: list[PMaxEntry], t: float) -> float:
    for e in sch:
        if e.start_s <= t < e.start_s + e.duration_s:
            return e.p_max_w
    return 0.0


def ev_plan(sch: list[PMaxEntry], energy_kwh: float, depart_s: int, ev_max_w: float, tariff: np.ndarray | None = None, step_s: int = 900, eta: float = 0.92) -> dict:
    """Cheapest-first fill. ``tariff`` has one price per step (default flat = earliest-first)."""
    horizon = min(depart_s, sch[-1].start_s + sch[-1].duration_s)
    n = int(horizon // step_s)
    price = np.zeros(n) if tariff is None else np.asarray(tariff[:n], float)
    if tariff is None:
        price = np.arange(n, dtype=float) * 1e-6
    cap_kwh = np.array([min(ev_max_w, _pmax_at(sch, k * step_s)) * step_s / 3.6e6 * eta for k in range(n)])
    need = energy_kwh; kwh = np.zeros(n)
    for k in np.argsort(price, kind="stable"):
        take = min(cap_kwh[k], need); kwh[k] = take; need -= take
        if need <= 1e-12:
            break
    prof = [{"start_s": int(k * step_s), "max_power_w": float(kwh[k] / eta * 3.6e6 / step_s)} for k in range(n)]
    return {"profile": prof, "delivered_kwh": float(kwh.sum()), "shortfall_kwh": float(max(need, 0.0)), "step_s": step_s, "cost": float((kwh * price).sum())}


def validate_profile(profile: list[dict], sch: list[PMaxEntry], step_s: int) -> tuple[bool, str]:
    for e in profile:
        if e["max_power_w"] > _pmax_at(sch, e["start_s"]) + 1e-6:
            return False, f"entry at {e['start_s']} s exceeds PMax"
        if e["start_s"] >= sch[-1].start_s + sch[-1].duration_s:
            return False, "entry after the end of the schedule"
    return True, ""


_AC = ["SessionSetup", "ServiceDiscovery", "PaymentServiceSelection", "PaymentDetails", "Authorization", "ChargeParameterDiscovery", "PowerDelivery", "ChargingStatus", "SessionStop"]


class SequenceChecker:
    """Allowed transitions for an AC session; ``PowerDelivery`` is used for both start and stop (``start=True/False``)."""
    NEXT = {None: {"SessionSetup"}, "SessionSetup": {"ServiceDiscovery"}, "ServiceDiscovery": {"PaymentServiceSelection"}, "PaymentServiceSelection": {"PaymentDetails", "Authorization"},
            "PaymentDetails": {"Authorization"}, "Authorization": {"Authorization", "ChargeParameterDiscovery"}, "ChargeParameterDiscovery": {"ChargeParameterDiscovery", "PowerDelivery"},
            "PowerDelivery:start": {"ChargingStatus", "PowerDelivery:stop"}, "ChargingStatus": {"ChargingStatus", "PowerDelivery:stop"}, "PowerDelivery:stop": {"SessionStop", "ChargeParameterDiscovery"},
            "SessionStop": set()}

    def __init__(self):
        self.state: str | None = None; self.done = False

    def feed(self, msg: str, start: bool | None = None) -> None:
        name = msg if msg != "PowerDelivery" else ("PowerDelivery:start" if start else "PowerDelivery:stop")
        if msg == "PowerDelivery" and start is None:
            raise ValueError("PowerDelivery needs start=True/False")
        if name not in self.NEXT.get(self.state, set()) and not (name == "PowerDelivery:start" and self.state == "ChargeParameterDiscovery"):
            raise ValueError(f"{name} not allowed after {self.state}")
        self.state = name
        self.done = name == "SessionStop"


# ======================================================================================================= V2G scheduling (bidirectional)
@dataclass
class ScheduleEntry:
    """One schedule interval offered by the charger. ``p_min_w`` < 0 allows discharge to the grid up to -p_min_w."""
    start_s: int
    duration_s: int
    p_max_w: float
    p_min_w: float = 0.0


def schedule_from_ocpp(composite: dict) -> list[ScheduleEntry]:
    """OCPP composite schedule (W) -> ISO schedule; an OCPP 2.1 ``dischargeLimit`` in a period becomes the discharge bound."""
    if composite["chargingRateUnit"] != "W":
        raise ValueError("convert the composite schedule to W first")
    per, dur, out = composite["chargingSchedulePeriod"], composite["duration"], []
    for i, p in enumerate(per):
        end = per[i + 1]["startPeriod"] if i + 1 < len(per) else dur
        out.append(ScheduleEntry(p["startPeriod"], end - p["startPeriod"], float(p["limit"]), -abs(float(p.get("dischargeLimit", 0.0)))))
    return out


def _bounds_at(sch: list[ScheduleEntry], t: float) -> tuple[float, float]:
    for e in sch:
        if e.start_s <= t < e.start_s + e.duration_s:
            return e.p_min_w, e.p_max_w
    return 0.0, 0.0


def bidirectional_plan(sch: list[ScheduleEntry], *, capacity_wh: float, soc_pct: float, target_soc_pct: float, min_soc_pct: float, depart_s: int,
                       ev_max_charge_w: float, ev_max_discharge_w: float, tariff: np.ndarray | None = None, step_s: int = 900,
                       eta_charge: float = 0.92, eta_discharge: float = 0.92, degradation_per_kwh: float = 0.0,
                       export_price: np.ndarray | None = None) -> dict:
    """V2G schedule: minimise  sum(price*charge - export_price*discharge)*dt + degradation*throughput  subject to the charger schedule, the EV power limits,
    min SoC <= SoC <= 100 % in every interval and SoC(departure) >= target (a penalised slack reports any shortfall instead of failing).

    Returns a signed profile (+ charge into the EV, - discharge to the grid) in ``step_s`` intervals, the SoC trajectory and the energy split."""
    from scipy.optimize import linprog
    if not (0 <= min_soc_pct <= soc_pct <= 100 and 0 <= target_soc_pct <= 100) or capacity_wh <= 0:
        raise ValueError("need 0 <= min SoC <= SoC <= 100, 0 <= target <= 100 and a positive capacity")
    if not (0 < eta_charge <= 1 and 0 < eta_discharge <= 1):
        raise ValueError("efficiencies must be in (0, 1]")
    horizon = min(depart_s, sch[-1].start_s + sch[-1].duration_s)
    n = int(horizon // step_s)
    if n <= 0:
        raise ValueError("no schedule interval before departure")
    h = step_s / 3600.0
    price = np.zeros(n) if tariff is None else np.asarray(tariff[:n], float)
    if len(price) < n:
        raise ValueError("tariff shorter than the planning horizon")
    export = price if export_price is None else np.asarray(export_price[:n], float)
    lo_hi = [_bounds_at(sch, k * step_s) for k in range(n)]
    c_max = np.array([max(0.0, min(ev_max_charge_w, hi)) for lo, hi in lo_hi])
    d_max = np.array([max(0.0, min(ev_max_discharge_w, -lo)) for lo, hi in lo_hi])
    soc0, smin, smax, target = (capacity_wh * x / 100.0 for x in (soc_pct, min_soc_pct, 100.0, target_soc_pct))
    penalty = 1e3 * (1.0 + float(np.max(np.abs(price))) + float(np.max(np.abs(export))) + degradation_per_kwh)
    # variables: c_0..c_{n-1}, d_0..d_{n-1} (W), shortfall s (Wh)
    cost = np.concatenate([(price + degradation_per_kwh) * h / 1000.0, (-export + degradation_per_kwh) * h / 1000.0, [penalty / 1000.0]])
    L = np.tril(np.ones((n, n)))                                   # cumulative sums -> SoC after each interval
    A_soc = np.hstack([L * eta_charge * h, -L * h / eta_discharge, np.zeros((n, 1))])
    A_ub = np.vstack([A_soc, -A_soc, np.concatenate([-A_soc[-1, :-1], [-1.0]])[None, :]])
    b_ub = np.concatenate([np.full(n, smax - soc0), np.full(n, soc0 - smin), [soc0 - target]])
    bounds = [(0.0, x) for x in c_max] + [(0.0, x) for x in d_max] + [(0.0, None)]
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0:
        raise ValueError(f"V2G plan infeasible: {res.message}")
    c, d, short = res.x[:n], res.x[n:2 * n], float(res.x[-1])
    c[c < 1e-6] = 0.0; d[d < 1e-6] = 0.0
    p = c - d
    soc_wh = soc0 + np.cumsum(c * eta_charge * h - d * h / eta_discharge)
    return {"profile": [{"start_s": int(k * step_s), "power_w": float(p[k])} for k in range(n)], "step_s": step_s,
            "soc_pct": [float(x / capacity_wh * 100.0) for x in soc_wh], "charged_kwh": float(c.sum() * h / 1000.0),
            "discharged_kwh": float(d.sum() * h / 1000.0), "shortfall_kwh": short / 1000.0 if short > 1e-6 else 0.0,
            "cost": float(np.dot(price, c) * h / 1000.0 - np.dot(export, d) * h / 1000.0)}


def validate_bidirectional_profile(profile: list[dict], sch: list[ScheduleEntry], ev_max_charge_w: float | None = None,
                                   ev_max_discharge_w: float | None = None) -> tuple[bool, str]:
    end = sch[-1].start_s + sch[-1].duration_s
    for e in profile:
        p, t = float(e["power_w"]), e["start_s"]
        if t >= end:
            return False, "entry after the end of the schedule"
        lo, hi = _bounds_at(sch, t)
        if p > hi + 1e-6:
            return False, f"entry at {t} s exceeds PMax"
        if p < lo - 1e-6:
            return False, f"entry at {t} s discharges more than the schedule allows"
        if ev_max_charge_w is not None and p > ev_max_charge_w + 1e-6:
            return False, f"entry at {t} s exceeds the EV charge limit"
        if ev_max_discharge_w is not None and -p > ev_max_discharge_w + 1e-6:
            return False, f"entry at {t} s exceeds the EV discharge limit"
    return True, ""


# ======================================================================================================= message layer
NS_DEF, NS_HDR, NS_BODY, NS_TYPES = ("urn:iso:15118:2:2013:MsgDef", "urn:iso:15118:2:2013:MsgHeader", "urn:iso:15118:2:2013:MsgBody",
                                     "urn:iso:15118:2:2013:MsgDataTypes")
OK, FAILED = "OK", "FAILED"
RESPONSE_CODES = {"OK", "OK_NewSessionEstablished", "OK_OldSessionJoined", "FAILED", "FAILED_SequenceError", "FAILED_UnknownSession",
                  "FAILED_ServiceSelectionInvalid", "FAILED_PaymentSelectionInvalid", "FAILED_WrongEnergyTransferMode", "FAILED_WrongChargeParameter",
                  "FAILED_TariffSelectionInvalid", "FAILED_ChargingProfileInvalid", "FAILED_PowerDeliveryNotApplied"}
MESSAGES = ("SessionSetup", "ServiceDiscovery", "PaymentServiceSelection", "Authorization", "ChargeParameterDiscovery", "PowerDelivery",
            "ChargingStatus", "SessionStop")
LIST_TAGS = {"SAScheduleTuple", "PMaxScheduleEntry", "ProfileEntry", "EnergyTransferMode", "SelectedService", "PaymentOption"}
UNITS = {"W", "Wh", "A", "V", "s", "h"}


class V2GError(ValueError):
    pass


@dataclass(frozen=True)
class PhysicalValue:
    """ISO 15118-2 PhysicalValueType: value (Int16) x 10^multiplier (-3..3) in ``unit``."""
    multiplier: int
    unit: str
    value: int

    def __post_init__(self):
        if not -3 <= self.multiplier <= 3 or not -32768 <= self.value <= 32767 or self.unit not in UNITS:
            raise V2GError(f"invalid PhysicalValue {self}")

    @classmethod
    def of(cls, x: float, unit: str) -> "PhysicalValue":
        """Smallest multiplier (>= -3) that keeps the value inside Int16 with the best resolution."""
        for m in range(-3, 4):
            v = round(x / 10.0 ** m)
            if -32768 <= v <= 32767:
                return cls(m, unit, int(v))
        raise V2GError(f"{x} {unit} does not fit a PhysicalValue")

    @property
    def x(self) -> float:
        return self.value * 10.0 ** self.multiplier


@dataclass
class V2GMessage:
    name: str                       # e.g. "ChargeParameterDiscoveryReq"
    session_id: str                 # 8 bytes as 16 hex digits ("00" * 8 before SessionSetup)
    body: dict = field(default_factory=dict)

    @property
    def kind(self) -> str:
        return self.name[:-3]

    @property
    def is_request(self) -> bool:
        return self.name.endswith("Req")


def _tag(ns, name):
    return f"{{{ns}}}{name}"


def _put(parent, key, val):
    if isinstance(val, list):
        for item in val:
            _put(parent, key, item)
        return
    e = ET.SubElement(parent, _tag(NS_TYPES if parent.tag.startswith("{" + NS_TYPES) or key in LIST_TAGS else NS_BODY, key))
    if isinstance(val, PhysicalValue):
        for k, v in (("Multiplier", val.multiplier), ("Unit", val.unit), ("Value", val.value)):
            ET.SubElement(e, _tag(NS_TYPES, k)).text = str(v)
    elif isinstance(val, dict):
        for k, v in val.items():
            _put(e, k, v)
    elif isinstance(val, bool):
        e.text = "true" if val else "false"
    else:
        e.text = str(val)


def _local(t):
    return t.split("}", 1)[1] if "}" in t else t


def _get(e):
    kids = list(e)
    if not kids:
        t = (e.text or "").strip()
        if t in ("true", "false"):
            return t == "true"
        try:
            return int(t)
        except ValueError:
            try:
                return float(t)
            except ValueError:
                return t
    names = [_local(k.tag) for k in kids]
    if names == ["Multiplier", "Unit", "Value"]:
        return PhysicalValue(int(kids[0].text), kids[1].text, int(kids[2].text))
    out: dict = {}
    for k, name in zip(kids, names):
        v = _get(k)
        if name in LIST_TAGS:
            out.setdefault(name, []).append(v)
        elif name in out:
            raise V2GError(f"repeated element {name}")
        else:
            out[name] = v
    return out


def encode_xml(msg: V2GMessage) -> bytes:
    if msg.kind not in MESSAGES or msg.name[-3:] not in ("Req", "Res"):
        raise V2GError(f"unknown message {msg.name}")
    if len(msg.session_id) != 16 or any(c not in "0123456789ABCDEFabcdef" for c in msg.session_id):
        raise V2GError("SessionID must be 8 bytes (16 hex digits)")
    for prefix, ns in (("v2g", NS_DEF), ("h", NS_HDR), ("b", NS_BODY), ("t", NS_TYPES)):
        ET.register_namespace(prefix, ns)
    root = ET.Element(_tag(NS_DEF, "V2G_Message"))
    ET.SubElement(ET.SubElement(root, _tag(NS_DEF, "Header")), _tag(NS_HDR, "SessionID")).text = msg.session_id.upper()
    body = ET.SubElement(root, _tag(NS_DEF, "Body"))
    m = ET.SubElement(body, _tag(NS_BODY, msg.name))
    for k, v in msg.body.items():
        _put(m, k, v)
    return ET.tostring(root)


def decode_xml(data: bytes) -> V2GMessage:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        raise V2GError(f"malformed XML: {e}") from e
    if root.tag != _tag(NS_DEF, "V2G_Message"):
        raise V2GError("not a V2G_Message")
    sid = root.findtext(f"{_tag(NS_DEF, 'Header')}/{_tag(NS_HDR, 'SessionID')}")
    body = root.find(_tag(NS_DEF, "Body"))
    if sid is None or body is None or len(body) != 1:
        raise V2GError("V2G_Message needs a Header/SessionID and exactly one body element")
    m = body[0]
    name = _local(m.tag)
    if name[:-3] not in MESSAGES or name[-3:] not in ("Req", "Res"):
        raise V2GError(f"unknown message {name}")
    payload = _get(m) if len(m) else {}
    return V2GMessage(name, sid.strip(), payload if isinstance(payload, dict) else {})


# ------------------------------------------------------------------------------------------------------- V2GTP framing
V2GTP_VERSION = 0x01
PT_EXI = 0x8001                     # EXI-encoded V2G message (ISO 15118-2)
PT_SDP_REQ, PT_SDP_RES = 0x9000, 0x9001
PT_XML_SIM = 0xA000                 # manufacturer-specific range: GRID-OS XML payload for simulation / tests (NOT on a real vehicle link)
MAX_PAYLOAD = 64 * 1024


def v2gtp_frame(payload: bytes, payload_type: int = PT_EXI) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise V2GError("V2GTP payload too large")
    return struct.pack(">BBHI", V2GTP_VERSION, V2GTP_VERSION ^ 0xFF, payload_type, len(payload)) + payload


def v2gtp_parse(buf: bytes, max_payload: int = MAX_PAYLOAD):
    """-> (payload_type, payload, bytes consumed), or None if ``buf`` does not yet hold a whole message. Raises V2GError on a bad header."""
    if len(buf) < 8:
        return None
    ver, inv, ptype, ln = struct.unpack_from(">BBHI", buf, 0)
    if ver != V2GTP_VERSION or inv != ver ^ 0xFF:
        raise V2GError("V2GTP header: wrong protocol version / inverse")
    if ln > max_payload:
        raise V2GError("V2GTP payload length exceeds the limit")
    if len(buf) < 8 + ln:
        return None
    return ptype, bytes(buf[8:8 + ln]), 8 + ln


class XmlCodec:
    """Simulation codec: the XML document itself, under the manufacturer-specific payload type 0xA000."""
    payload_type = PT_XML_SIM

    def encode(self, xml: bytes) -> bytes:
        return xml

    def decode(self, data: bytes) -> bytes:
        return data


def to_wire(msg: V2GMessage, codec=None) -> bytes:
    codec = codec or XmlCodec()
    return v2gtp_frame(codec.encode(encode_xml(msg)), codec.payload_type)


def from_wire(frame: bytes, codec=None) -> V2GMessage:
    codec = codec or XmlCodec()
    r = v2gtp_parse(frame)
    if r is None or r[2] != len(frame):
        raise V2GError("incomplete or trailing V2GTP data")
    if r[0] != codec.payload_type:
        raise V2GError(f"payload type {r[0]:#06x} does not match the codec ({codec.payload_type:#06x})")
    return decode_xml(codec.decode(r[1]))


def _pv(x: float, unit: str) -> PhysicalValue:
    return PhysicalValue.of(x, unit)


def schedule_to_body(tuple_id: int, sch: list[ScheduleEntry]) -> dict:
    return {"SAScheduleTupleID": tuple_id, "PMaxSchedule": {"PMaxScheduleEntry": [
        {"RelativeTimeInterval": {"start": e.start_s, "duration": e.duration_s}, "PMax": _pv(e.p_max_w, "W"), "PMin": _pv(e.p_min_w, "W")} for e in sch]}}


def schedule_from_body(t: dict) -> tuple[int, list[ScheduleEntry]]:
    out = []
    for e in t["PMaxSchedule"]["PMaxScheduleEntry"]:
        iv = e["RelativeTimeInterval"]
        out.append(ScheduleEntry(int(iv["start"]), int(iv["duration"]), e["PMax"].x, e["PMin"].x if "PMin" in e else 0.0))
    return int(t["SAScheduleTupleID"]), out


def profile_to_body(profile: list[dict]) -> dict:
    return {"ProfileEntry": [{"ChargingProfileEntryStart": int(e["start_s"]), "ChargingProfileEntryMaxPower": _pv(float(e["power_w"]), "W")} for e in profile]}


def profile_from_body(b: dict) -> list[dict]:
    return [{"start_s": int(e["ChargingProfileEntryStart"]), "power_w": e["ChargingProfileEntryMaxPower"].x} for e in b.get("ProfileEntry", [])]


# ======================================================================================================= SECC (charger side)
class Secc:
    """Charger state machine: one session at a time, every answer carries an ISO response code; a sequence error ends the session."""

    def __init__(self, evse_id: str, schedules: dict[int, list[ScheduleEntry]], *, evse_max_charge_w: float, evse_max_discharge_w: float = 0.0,
                 nominal_voltage_v: float = 400.0, clock=time.monotonic, session_id: str = "A1B2C3D4E5F60718", tariff: list | None = None):
        if not schedules:
            raise ValueError("at least one SAScheduleTuple is needed")
        self.evse_id, self.schedules, self.tariff = evse_id, schedules, tariff
        self.max_c, self.max_d, self.v_nom = evse_max_charge_w, evse_max_discharge_w, nominal_voltage_v
        self.clock, self._sid = clock, session_id.upper()
        self.reset()

    def reset(self):
        self.seq = SequenceChecker()
        self.session: str | None = None
        self.mode: str | None = None
        self.ev: dict = {}
        self.tuple_id: int | None = None
        self.profile: list[dict] = []
        self.t0: float | None = None
        self.t_meter: float = 0.0
        self.meter_wh = 0.0                  # net energy into the EV (Wh)
        self.discharged_wh = 0.0             # energy fed back to the grid (Wh)
        self.log: list[tuple[str, str]] = []

    # metering: integrate the applied signed profile between status polls
    def _applied(self, t_rel: float) -> float:
        p = 0.0
        for e in self.profile:
            if e["start_s"] <= t_rel:
                p = e["power_w"]
        return p

    def _advance(self) -> None:
        if self.t0 is None:
            return
        now = self.clock() - self.t0
        step = sorted({e["start_s"] for e in self.profile if self.t_meter < e["start_s"] < now} | {self.t_meter, now})
        for a, b in zip(step, step[1:]):
            p = self._applied(a)
            self.meter_wh += p * (b - a) / 3600.0
            if p < 0:
                self.discharged_wh += -p * (b - a) / 3600.0
        self.t_meter = now

    def _res(self, req: V2GMessage, code: str, **body) -> V2GMessage:
        self.log.append((req.name, code))
        return V2GMessage(req.kind + "Res", self.session or "00" * 8, {"ResponseCode": code, **body})

    def handle(self, req: V2GMessage) -> V2GMessage:
        if not req.is_request:
            return self._res(req, "FAILED")
        kind = req.kind
        if kind != "SessionSetup" and req.session_id.upper() != (self.session or ""):
            return self._res(req, "FAILED_UnknownSession")
        start = None
        if kind == "PowerDelivery":
            start = req.body.get("ChargeProgress") == "Start"
        try:
            if kind == "SessionSetup" and self.seq.state is not None:
                self.reset()
            self.seq.feed(kind, start)
        except ValueError:
            res = self._res(req, "FAILED_SequenceError")
            self.reset()
            return res
        return getattr(self, "_" + kind)(req)

    def _SessionSetup(self, req):
        self.session = self._sid
        return self._res(req, "OK_NewSessionEstablished", EVSEID=self.evse_id, EVSETimeStamp=int(time.time()))

    def _ServiceDiscovery(self, req):
        modes = ["AC_three_phase_core"] + (["AC_BPT"] if self.max_d > 0 else [])
        return self._res(req, OK, PaymentOptionList={"PaymentOption": ["ExternalPayment"]},
                         ChargeService={"ServiceID": 1, "ServiceCategory": "EVCharging", "FreeService": False,
                                        "SupportedEnergyTransferMode": {"EnergyTransferMode": modes}})

    def _PaymentServiceSelection(self, req):
        if req.body.get("SelectedPaymentOption") != "ExternalPayment":
            return self._res(req, "FAILED_PaymentSelectionInvalid")
        return self._res(req, OK)

    def _Authorization(self, req):
        return self._res(req, OK, EVSEProcessing="Finished")

    def _ChargeParameterDiscovery(self, req):
        b = req.body
        mode = b.get("RequestedEnergyTransferMode")
        if mode not in ("AC_three_phase_core", "AC_BPT") or (mode == "AC_BPT" and self.max_d <= 0):
            return self._res(req, "FAILED_WrongEnergyTransferMode")
        p = b.get("AC_EVChargeParameter") or b.get("AC_EVBidirectionalParameter")
        if not isinstance(p, dict) or not isinstance(p.get("EVMaxCurrent"), PhysicalValue) or not isinstance(p.get("EVMaxVoltage"), PhysicalValue):
            return self._res(req, "FAILED_WrongChargeParameter")
        self.mode, self.ev = mode, p
        ev_dis = p["EVMaximumDischargePower"].x if mode == "AC_BPT" and "EVMaximumDischargePower" in p else 0.0
        tuples = []
        for tid, sch in sorted(self.schedules.items()):
            clipped = [ScheduleEntry(e.start_s, e.duration_s, min(e.p_max_w, self.max_c), max(e.p_min_w, -self.max_d) if ev_dis > 0 else 0.0) for e in sch]
            tuples.append(schedule_to_body(tid, clipped))
        body = {"EVSEProcessing": "Finished", "SAScheduleList": {"SAScheduleTuple": tuples},
                "AC_EVSEChargeParameter": {"EVSENominalVoltage": _pv(self.v_nom, "V"), "EVSEMaxCurrent": _pv(self.max_c / self.v_nom / 3 ** 0.5, "A"),
                                           "EVSEMaximumChargePower": _pv(self.max_c, "W"), "EVSEMaximumDischargePower": _pv(self.max_d if ev_dis > 0 else 0.0, "W")}}
        return self._res(req, OK, **body)

    def _PowerDelivery(self, req):
        b = req.body
        prog = b.get("ChargeProgress")
        if prog not in ("Start", "Stop", "Renegotiate"):
            return self._res(req, FAILED)
        if prog != "Start":
            self._advance()
            self.profile, self.t0 = [], None
            return self._res(req, OK, AC_EVSEStatus={"NotificationMaxDelay": 0, "EVSENotification": "None"})
        tid = b.get("SAScheduleTupleID")
        if tid not in self.schedules:
            self.seq.state = "ChargeParameterDiscovery"           # nothing was started: the EV may pick a valid tuple
            return self._res(req, "FAILED_TariffSelectionInvalid")
        prof = profile_from_body(b.get("ChargingProfile", {}))
        sch = [ScheduleEntry(e.start_s, e.duration_s, min(e.p_max_w, self.max_c), max(e.p_min_w, -self.max_d) if self.mode == "AC_BPT" else 0.0)
               for e in self.schedules[tid]]
        ev_c = self.ev.get("EVMaximumChargePower").x if isinstance(self.ev.get("EVMaximumChargePower"), PhysicalValue) else None
        ev_d = self.ev.get("EVMaximumDischargePower").x if isinstance(self.ev.get("EVMaximumDischargePower"), PhysicalValue) else 0.0
        ok, why = validate_bidirectional_profile(prof, sch, ev_c, ev_d if self.mode == "AC_BPT" else 0.0)
        if not prof or not ok or [e["start_s"] for e in prof] != sorted(e["start_s"] for e in prof):
            self.seq.state = "ChargeParameterDiscovery"           # the EV may correct the profile and try again
            return self._res(req, "FAILED_ChargingProfileInvalid", AC_EVSEStatus={"NotificationMaxDelay": 0, "EVSENotification": "None"})
        self.tuple_id, self.profile = tid, prof
        self.t0, self.t_meter = self.clock(), 0.0
        return self._res(req, OK, AC_EVSEStatus={"NotificationMaxDelay": 0, "EVSENotification": "None"})

    def _ChargingStatus(self, req):
        self._advance()
        t = self.clock() - (self.t0 or self.clock())
        return self._res(req, OK, EVSEID=self.evse_id, SAScheduleTupleID=self.tuple_id or 0, EVSEMaxCurrent=_pv(self.max_c / self.v_nom / 3 ** 0.5, "A"),
                         MeterInfo={"MeterID": self.evse_id, "MeterReading": int(round(self.meter_wh))}, ReceiptRequired=False,
                         TargetPower=_pv(self._applied(t), "W"))

    def _SessionStop(self, req):
        res = self._res(req, OK)
        self.session = None
        return res


# ======================================================================================================= EVCC (vehicle side)
class Evcc:
    """Vehicle: runs the AC (or AC_BPT, i.e. V2G) session against any transport ``send(V2GMessage) -> V2GMessage``."""

    def __init__(self, *, evcc_id: str = "0A1B2C3D4E5F", capacity_wh: float, soc_pct: float, target_soc_pct: float, min_soc_pct: float = 20.0,
                 depart_s: int, max_charge_w: float, max_discharge_w: float = 0.0, max_voltage_v: float = 400.0, tariff=None,
                 step_s: int = 900, degradation_per_kwh: float = 0.0):
        self.id, self.cap, self.soc, self.target, self.min_soc = evcc_id, capacity_wh, soc_pct, target_soc_pct, min_soc_pct
        self.depart, self.max_c, self.max_d, self.v_max = depart_s, max_charge_w, max_discharge_w, max_voltage_v
        self.tariff, self.step, self.deg = tariff, step_s, degradation_per_kwh
        self.session = "00" * 8
        self.trace: list[tuple[str, str]] = []
        self.plan: dict | None = None

    def _call(self, send, name: str, **body) -> V2GMessage:
        res = send(V2GMessage(name + "Req", self.session, body))
        if res.name != name + "Res":
            raise V2GError(f"expected {name}Res, got {res.name}")
        code = res.body.get("ResponseCode")
        if code not in RESPONSE_CODES:
            raise V2GError(f"invalid ResponseCode {code}")
        self.trace.append((name, code))
        if code.startswith("FAILED"):
            raise V2GError(f"{name}: {code}")
        return res

    def parameters(self, bidirectional: bool) -> dict:
        p = {"DepartureTime": self.depart, "EAmount": _pv(max(0.0, (self.target - self.soc) / 100.0 * self.cap), "Wh"),
             "EVMaxVoltage": _pv(self.v_max, "V"), "EVMaxCurrent": _pv(self.max_c / self.v_max / 3 ** 0.5, "A"),
             "EVMinCurrent": _pv(6.0, "A"), "EVMaximumChargePower": _pv(self.max_c, "W")}
        if bidirectional:
            p.update({"EVMaximumDischargePower": _pv(self.max_d, "W"), "EVPresentSOC": int(round(self.soc)), "EVTargetSOC": int(round(self.target)),
                      "EVMinimumSOC": int(round(self.min_soc))})
        return p

    def run(self, send, status_polls: int = 4, between=None) -> dict:
        """Whole session. ``between(i)`` is called after each ChargingStatus (tests advance a fake clock there)."""
        res = self._call(send, "SessionSetup", EVCCID=self.id)
        self.session = res.session_id
        res = self._call(send, "ServiceDiscovery")
        offered = res.body["ChargeService"]["SupportedEnergyTransferMode"]["EnergyTransferMode"]
        bidi = self.max_d > 0 and "AC_BPT" in offered
        self._call(send, "PaymentServiceSelection", SelectedPaymentOption="ExternalPayment",
                   SelectedServiceList={"SelectedService": [{"ServiceID": 1}]})
        self._call(send, "Authorization")
        key = "AC_EVBidirectionalParameter" if bidi else "AC_EVChargeParameter"
        res = self._call(send, "ChargeParameterDiscovery", MaxEntriesSAScheduleTuple=12,
                         RequestedEnergyTransferMode="AC_BPT" if bidi else "AC_three_phase_core", **{key: self.parameters(bidi)})
        evse = res.body["AC_EVSEChargeParameter"]
        best = None
        for t in res.body["SAScheduleList"]["SAScheduleTuple"]:
            tid, sch = schedule_from_body(t)
            plan = bidirectional_plan(sch, capacity_wh=self.cap, soc_pct=self.soc, target_soc_pct=self.target, min_soc_pct=min(self.min_soc, self.soc),
                                      depart_s=self.depart, ev_max_charge_w=min(self.max_c, evse["EVSEMaximumChargePower"].x),
                                      ev_max_discharge_w=min(self.max_d, evse["EVSEMaximumDischargePower"].x) if bidi else 0.0,
                                      tariff=self.tariff, step_s=self.step, degradation_per_kwh=self.deg)
            rank = (plan["shortfall_kwh"], plan["cost"])
            if best is None or rank < best[0]:
                best = (rank, tid, plan)
        _, tid, self.plan = best
        self._call(send, "PowerDelivery", ChargeProgress="Start", SAScheduleTupleID=tid, ChargingProfile=profile_to_body(self.plan["profile"]))
        meter = []
        for i in range(status_polls):
            res = self._call(send, "ChargingStatus")
            meter.append(res.body["MeterInfo"]["MeterReading"])
            if between:
                between(i)
        self._call(send, "PowerDelivery", ChargeProgress="Stop", SAScheduleTupleID=tid)
        self._call(send, "SessionStop", ChargingSession="Terminate")
        return {"tuple_id": tid, "bidirectional": bidi, "plan": self.plan, "meter_wh": meter, "trace": list(self.trace)}


def loopback(secc: Secc, codec=None):
    """In-memory transport that still goes through V2GTP framing and the codec in both directions (byte-exact path)."""
    def send(msg: V2GMessage) -> V2GMessage:
        return from_wire(to_wire(secc.handle(from_wire(to_wire(msg, codec), codec)), codec), codec)
    return send


# ------------------------------------------------------------------------------------------------------- TCP transport
def _recv_frame(sock, max_payload: int = MAX_PAYLOAD) -> bytes:
    buf = b""
    while True:
        r = v2gtp_parse(buf, max_payload)
        if r is not None:
            return buf[:r[2]]
        chunk = sock.recv(65536)
        if not chunk:
            raise ConnectionError("V2GTP peer closed the connection")
        buf += chunk


class SeccTcpServer:
    """One SECC behind a TCP socket (ISO 15118 runs V2GTP over TCP/TLS; TLS is out of scope here)."""

    def __init__(self, secc: Secc, host: str = "127.0.0.1", port: int = 0, codec=None):
        self.secc, self.codec = secc, codec or XmlCodec()
        self.sock = socket.create_server((host, port))
        self.port = self.sock.getsockname()[1]
        self.errors: list[str] = []
        self._stop = False
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def start(self):
        self.thread.start(); return self

    def _serve(self):
        self.sock.settimeout(0.2)
        while not self._stop:
            try:
                conn, _ = self.sock.accept()
            except (socket.timeout, OSError):
                continue
            with conn:
                conn.settimeout(5.0)
                try:
                    while True:
                        req = from_wire(_recv_frame(conn), self.codec)
                        conn.sendall(to_wire(self.secc.handle(req), self.codec))
                except (ConnectionError, socket.timeout, OSError):
                    pass
                except V2GError as e:                     # malformed input: drop the connection, never crash the server
                    self.errors.append(str(e))

    def stop(self):
        self._stop = True
        self.sock.close()
        self.thread.join(timeout=2)


def tcp_transport(host: str, port: int, codec=None, timeout: float = 5.0):
    codec = codec or XmlCodec()
    sock = socket.create_connection((host, port), timeout=timeout)

    def send(msg: V2GMessage) -> V2GMessage:
        sock.sendall(to_wire(msg, codec))
        return from_wire(_recv_frame(sock), codec)
    send.close = sock.close
    return send
