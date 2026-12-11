"""EV fleet smart-charging optimiser + OCPP 2.0.1 SetChargingProfile builder/validator.

Optimiser (LP): minimise energy cost subject to a site power limit per interval (e.g. a DLR/transformer-derived cap), per-charger limit, and each vehicle receiving its required energy
before departure (infeasible fleets are reported, never silently under-served). OCPP: Call/CallResult/CallError framing and the SetChargingProfile payload (profile purpose/kind,
schedule periods with strictly increasing ``startPeriod`` beginning at 0). Scope: this is the CSMS-side message construction/validation for smart charging; the WebSocket/TLS transport,
the Security Profile 2/3 handshake and ISO 15118 (PnC / V2G) are NOT implemented here."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

PURPOSES = {"ChargingStationMaxProfile", "TxDefaultProfile", "TxProfile"}
KINDS = {"Absolute", "Recurring", "Relative"}
UNITS = {"W", "A"}


class OcppError(ValueError):
    pass


@dataclass
class Ev:
    evse_id: int
    need_kwh: float
    arrive: int            # first interval index it can charge
    depart: int            # exclusive end index
    max_kw: float = 11.0


def optimise_fleet(evs: list, price: np.ndarray, site_limit_kw: np.ndarray, dt_h: float = 0.25) -> dict:
    T, n = len(price), len(evs)
    if n == 0:
        return {"feasible": True, "schedule_kw": np.zeros((0, T)), "cost": 0.0}
    c = np.repeat(np.asarray(price, float) * dt_h, n)                       # variable p[e, t] flattened as t*n + e
    bounds = [(0.0, ev.max_kw if ev.arrive <= t < ev.depart else 0.0) for t in range(T) for ev in evs]
    A_ub = np.zeros((T, T * n)); b_ub = np.asarray(site_limit_kw, float)
    for t in range(T):
        A_ub[t, t * n:(t + 1) * n] = 1.0
    A_eq = np.zeros((n, T * n)); b_eq = np.array([ev.need_kwh for ev in evs])
    for e in range(n):
        A_eq[e, e::n] = dt_h
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if r.status != 0:
        return {"feasible": False, "message": "fleet cannot be served within the site limit and departure times", "schedule_kw": None, "cost": None}
    return {"feasible": True, "schedule_kw": r.x.reshape(T, n).T, "cost": float(r.fun)}


def build_set_charging_profile(evse_id: int, schedule_kw: np.ndarray, dt_s: int = 900, profile_id: int = 1, stack_level: int = 0, purpose: str = "TxProfile",
                               kind: str = "Absolute", phases: int = 3, uid: str | None = None) -> list:
    """OCPP 2.0.1 Call: [2, uid, "SetChargingProfile", {...}] with W limits, consecutive equal values merged into one period."""
    periods, last = [], None
    for k, kw in enumerate(schedule_kw):
        w = round(float(kw) * 1000.0, 1)
        if w != last:
            periods.append({"startPeriod": k * dt_s, "limit": w, "numberPhases": phases})
            last = w
    msg = [2, uid or str(uuid.uuid4()), "SetChargingProfile", {"evseId": evse_id, "chargingProfile": {
        "id": profile_id, "stackLevel": stack_level, "chargingProfilePurpose": purpose, "chargingProfileKind": kind,
        "chargingSchedule": [{"id": profile_id, "chargingRateUnit": "W", "chargingSchedulePeriod": periods}]}}]
    validate_call(msg)
    return msg


def validate_call(msg) -> None:
    if isinstance(msg, (str, bytes)):
        msg = json.loads(msg)
    if not isinstance(msg, list) or len(msg) < 3 or msg[0] not in (2, 3, 4):
        raise OcppError("not an OCPP-J frame")
    if msg[0] != 2:
        return
    if not isinstance(msg[1], str) or not 0 < len(msg[1]) <= 36 or not isinstance(msg[2], str):
        raise OcppError("bad uniqueId/action")
    if msg[2] != "SetChargingProfile":
        return
    p = msg[3]
    if not isinstance(p.get("evseId"), int) or p["evseId"] < 0:
        raise OcppError("evseId must be a non-negative integer")
    cp = p.get("chargingProfile") or {}
    if cp.get("chargingProfilePurpose") not in PURPOSES or cp.get("chargingProfileKind") not in KINDS:
        raise OcppError("bad chargingProfilePurpose/Kind")
    if not isinstance(cp.get("stackLevel"), int) or cp["stackLevel"] < 0 or not isinstance(cp.get("id"), int):
        raise OcppError("bad id/stackLevel")
    scheds = cp.get("chargingSchedule") or []
    if not scheds or len(scheds) > 3:
        raise OcppError("1-3 chargingSchedule entries required")
    for s in scheds:
        if s.get("chargingRateUnit") not in UNITS:
            raise OcppError("bad chargingRateUnit")
        per = s.get("chargingSchedulePeriod") or []
        if not per or per[0].get("startPeriod") != 0:
            raise OcppError("first period must start at 0")
        for a, b in zip(per, per[1:]):
            if b["startPeriod"] <= a["startPeriod"]:
                raise OcppError("startPeriod must be strictly increasing")
        if any((not isinstance(x.get("limit"), (int, float))) or x["limit"] < 0 or x["limit"] != x["limit"] for x in per):
            raise OcppError("limit must be a finite non-negative number")
