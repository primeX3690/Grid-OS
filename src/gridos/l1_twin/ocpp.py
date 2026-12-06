"""Layer 1 - OCPP 1.6J (JSON over WebSocket) message layer for EV charge points: framing, SetChargingProfile building/validation, and a charge-point side limit calculator.

Frames (OCPP-J): CALL ``[2, id, action, payload]``, CALLRESULT ``[3, id, payload]``, CALLERROR ``[4, id, code, description, details]``; ``id`` is a string of at most 36 characters.
Smart charging subset: ``SetChargingProfile`` with ``ChargePointMaxProfile`` (cap for the whole charge point) and ``TxProfile`` (per transaction), ``stackLevel`` precedence (the highest
valid stack level wins within a purpose), ``chargingRateUnit`` W or A, periods with strictly increasing ``startPeriod`` from 0. ``effective_limit`` returns what a charge point would
actually allow now: min(connector hardware limit, ChargePointMaxProfile, TxProfile).
Simplification: a ChargePointMaxProfile is applied as a per-connector cap; a cap on the SUM over several connectors is not modelled (conservative for one connector, wrong for several).
Out of scope: the WebSocket transport itself, security profiles 1-3 (TLS / client certificates), OCPP 2.0.1 (different message set and ISO 15118 integration), and conformance testing.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field

RATE_UNITS = ("W", "A")
PURPOSES = ("ChargePointMaxProfile", "TxDefaultProfile", "TxProfile")


class OcppError(ValueError):
    pass


def call(action: str, payload: dict, msg_id: str | None = None) -> str:
    mid = msg_id or uuid.uuid4().hex[:32]
    if len(mid) > 36:
        raise OcppError("message id longer than 36 characters")
    return json.dumps([2, mid, action, payload], separators=(",", ":"))


def call_result(msg_id: str, payload: dict) -> str:
    return json.dumps([3, msg_id, payload], separators=(",", ":"))


def call_error(msg_id: str, code: str, description: str = "", details: dict | None = None) -> str:
    return json.dumps([4, msg_id, code, description, details or {}], separators=(",", ":"))


def parse(frame: str) -> tuple:
    try:
        m = json.loads(frame)
    except json.JSONDecodeError as e:
        raise OcppError(f"not JSON: {e}")
    if not isinstance(m, list) or len(m) < 3 or m[0] not in (2, 3, 4) or not isinstance(m[1], str) or len(m[1]) > 36:
        raise OcppError("not an OCPP-J frame")
    if m[0] == 2 and (len(m) != 4 or not isinstance(m[2], str) or not isinstance(m[3], dict)):
        raise OcppError("malformed CALL")
    if m[0] == 3 and (len(m) != 3 or not isinstance(m[2], dict)):
        raise OcppError("malformed CALLRESULT")
    if m[0] == 4 and len(m) != 5:
        raise OcppError("malformed CALLERROR")
    return tuple(m)


def charging_profile(profile_id: int, purpose: str, stack_level: int, periods: list[tuple[int, float]], unit: str = "W", duration_s: int | None = None, transaction_id: int | None = None) -> dict:
    if purpose not in PURPOSES:
        raise OcppError(f"purpose {purpose}")
    if unit not in RATE_UNITS:
        raise OcppError(f"unit {unit}")
    if stack_level < 0 or profile_id < 0:
        raise OcppError("negative id/stack level")
    if not periods or periods[0][0] != 0:
        raise OcppError("first period must start at 0")
    if any(b[0] <= a[0] for a, b in zip(periods, periods[1:])):
        raise OcppError("startPeriod must be strictly increasing")
    if any(l < 0 for _, l in periods):
        raise OcppError("negative limit")
    prof = {"chargingProfileId": profile_id, "stackLevel": stack_level, "chargingProfilePurpose": purpose, "chargingProfileKind": "Relative",
            "chargingSchedule": {"chargingRateUnit": unit, "chargingSchedulePeriod": [{"startPeriod": s, "limit": l} for s, l in periods]}}
    if duration_s is not None:
        prof["chargingSchedule"]["duration"] = duration_s
    if transaction_id is not None:
        if purpose != "TxProfile":
            raise OcppError("transactionId only with TxProfile")
        prof["transactionId"] = transaction_id
    return prof


def set_charging_profile(connector_id: int, profile: dict, msg_id: str | None = None) -> str:
    return call("SetChargingProfile", {"connectorId": connector_id, "csChargingProfiles": profile}, msg_id)


def token_to_profile(kw: float, valid_s: int, profile_id: int, stack_level: int = 1, transaction_id: int | None = None) -> dict:
    """Turn an EV-shaping allocation (kW for one period, see l4_ai.ev_shaping) into a TxProfile limit in W."""
    return charging_profile(profile_id, "TxProfile", stack_level, [(0, round(kw * 1000.0, 1))], "W", valid_s, transaction_id)


@dataclass
class ChargePoint:
    voltage_v: float = 230.0
    phases: int = 3
    connector_max_w: dict[int, float] = field(default_factory=lambda: {1: 22000.0})
    profiles: dict[tuple[int, str, int], dict] = field(default_factory=dict)       # (connector, purpose, stack) -> profile
    started_at_s: dict[tuple[int, str, int], float] = field(default_factory=dict)

    def _to_w(self, limit: float, unit: str) -> float:
        return limit if unit == "W" else limit * self.voltage_v * self.phases

    def handle(self, frame: str, now_s: float = 0.0) -> str:
        t = parse(frame)
        if t[0] != 2:
            raise OcppError("charge point only handles CALL here")
        _, mid, action, payload = t
        if action != "SetChargingProfile":
            return call_error(mid, "NotImplemented", action)
        try:
            cid = payload["connectorId"]; p = payload["csChargingProfiles"]
            purpose = p["chargingProfilePurpose"]; stack = p["stackLevel"]
            sched = p["chargingSchedule"]; per = sched["chargingSchedulePeriod"]
            if sched["chargingRateUnit"] not in RATE_UNITS or purpose not in PURPOSES:
                raise KeyError
            if per[0]["startPeriod"] != 0 or any(b["startPeriod"] <= a["startPeriod"] for a, b in zip(per, per[1:])) or any(x["limit"] < 0 for x in per):
                raise KeyError
            if purpose == "ChargePointMaxProfile" and cid != 0:
                return call_result(mid, {"status": "Rejected"})
            if cid != 0 and cid not in self.connector_max_w:
                return call_result(mid, {"status": "Rejected"})
        except (KeyError, TypeError, IndexError):
            return call_error(mid, "FormationViolation", "bad SetChargingProfile payload")
        self.profiles[(cid, purpose, stack)] = p; self.started_at_s[(cid, purpose, stack)] = now_s
        return call_result(mid, {"status": "Accepted"})

    def _limit(self, connector: int, purpose: str, now_s: float) -> float | None:
        keys = sorted([k for k in self.profiles if k[0] == (0 if purpose == "ChargePointMaxProfile" else connector) and k[1] == purpose], key=lambda k: -k[2])
        for k in keys:                                   # highest stack level that is still valid wins
            p = self.profiles[k]; sch = p["chargingSchedule"]; t0 = self.started_at_s[k]; el = now_s - t0
            if "duration" in sch and el >= sch["duration"]:
                continue
            lim = None
            for per in sch["chargingSchedulePeriod"]:
                if el >= per["startPeriod"]:
                    lim = self._to_w(per["limit"], sch["chargingRateUnit"])
            if lim is not None:
                return lim
        return None

    def effective_limit(self, connector: int, now_s: float = 0.0) -> float:
        lims = [self.connector_max_w[connector]]
        for purpose in ("ChargePointMaxProfile", "TxProfile"):
            x = self._limit(connector, purpose, now_s)
            if x is not None:
                lims.append(x)
        if len(lims) == 1:
            x = self._limit(connector, "TxDefaultProfile", now_s)
            if x is not None:
                lims.append(x)
        return min(lims)
