"""Layer 1 - OCPP 2.0.1 smart-charging subset: SetChargingProfile, NotifyEVChargingNeeds, GetCompositeSchedule (station side), with the validation rules of the profile model.

Differences from 1.6J that matter here (and are implemented): the request carries ``evseId`` and a ``chargingProfile`` whose ``chargingSchedule`` is a LIST (1-3 schedules, each with
an ``id``); purposes are ChargingStationExternalConstraints / ChargingStationMaxProfile / TxDefaultProfile / TxProfile; the answer is ``status`` plus an optional ``statusInfo``
(reasonCode). Rules checked: TxProfile needs transactionId and a started transaction; ChargingStationMaxProfile is for evseId 0 and may not be Relative; Absolute needs startSchedule; Recurring
needs recurrencyKind; periods strictly increasing from 0; limits >= 0; one schedule for ChargingStation* purposes.
Framing is the same OCPP-J frame as 1.6 (``gridos.l1_twin.ocpp`` call/call_result/call_error/parse are reused). Out of scope: transport/TLS security profiles, certificates (ISO 15118 PnC
messages), the rest of the message set, and conformance testing. ``composite_schedule`` takes the minimum of the applicable limits (ChargingStationExternalConstraints and MaxProfile
for the station, TxProfile over TxDefaultProfile per EVSE by stack level), sampled on a fixed step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from . import ocpp
from .ocpp import OcppError, call, call_error, call_result, parse

PURPOSES = ("ChargingStationExternalConstraints", "ChargingStationMaxProfile", "TxDefaultProfile", "TxProfile")
KINDS = ("Absolute", "Recurring", "Relative")
UNITS = ("W", "A")
ENERGY_TRANSFER = ("DC", "AC_single_phase", "AC_two_phase", "AC_three_phase")


def charging_profile(pid: int, purpose: str, stack: int, kind: str, periods: list[tuple[int, float]], unit: str = "W", start: datetime | None = None, duration_s: int | None = None,
                     transaction_id: str | None = None, recurrency: str | None = None, schedule_id: int = 1) -> dict:
    sched = {"id": schedule_id, "chargingRateUnit": unit, "chargingSchedulePeriod": [{"startPeriod": s, "limit": l} for s, l in periods]}
    if start is not None:
        sched["startSchedule"] = start.isoformat()
    if duration_s is not None:
        sched["duration"] = duration_s
    p = {"id": pid, "stackLevel": stack, "chargingProfilePurpose": purpose, "chargingProfileKind": kind, "chargingSchedule": [sched]}
    if transaction_id is not None:
        p["transactionId"] = transaction_id
    if recurrency is not None:
        p["recurrencyKind"] = recurrency
    return p


def set_charging_profile(evse_id: int, profile: dict, msg_id: str | None = None) -> str:
    return call("SetChargingProfile", {"evseId": evse_id, "chargingProfile": profile}, msg_id)


def validate_profile(evse_id: int, p: dict, active_transactions: dict[int, str] | None = None) -> tuple[bool, str]:
    """(ok, reasonCode) following the OCPP 2.0.1 reason-code vocabulary where one exists."""
    try:
        purpose, kind, stack = p["chargingProfilePurpose"], p["chargingProfileKind"], p["stackLevel"]
        sch = p["chargingSchedule"]
        if purpose not in PURPOSES or kind not in KINDS or not isinstance(stack, int) or stack < 0 or not (1 <= len(sch) <= 3):
            return False, "InvalidValue"
        for s in sch:
            if s["chargingRateUnit"] not in UNITS:
                return False, "InvalidValue"
            per = s["chargingSchedulePeriod"]
            if not per or per[0]["startPeriod"] != 0 or any(b["startPeriod"] <= a["startPeriod"] for a, b in zip(per, per[1:])) or any(x["limit"] < 0 for x in per):
                return False, "InvalidSchedule"
            if kind == "Absolute" and "startSchedule" not in s:
                return False, "InvalidSchedule"
        if kind == "Recurring" and "recurrencyKind" not in p:
            return False, "InvalidValue"
        if purpose in ("ChargingStationExternalConstraints", "ChargingStationMaxProfile"):
            if evse_id != 0 or kind == "Relative" or len(sch) != 1:
                return False, "InvalidValue"
        if purpose == "TxProfile":
            tx = p.get("transactionId")
            if tx is None:
                return False, "MissingParam"
            if active_transactions is not None and active_transactions.get(evse_id) != tx:
                return False, "TxNotFound"
    except (KeyError, TypeError, IndexError):
        return False, "FormatViolation"
    return True, ""


@dataclass
class ChargingStation:
    evse_max_w: dict[int, float] = field(default_factory=lambda: {1: 22000.0})
    voltage_v: float = 230.0
    phases: int = 3
    transactions: dict[int, str] = field(default_factory=dict)         # evseId -> transactionId
    profiles: dict[tuple[int, str, int], tuple[dict, datetime]] = field(default_factory=dict)
    needs: dict[int, dict] = field(default_factory=dict)

    def _w(self, limit: float, unit: str) -> float:
        return limit if unit == "W" else limit * self.voltage_v * self.phases

    def handle(self, frame: str, now: datetime) -> str:
        m = parse(frame)
        if m[0] != 2:
            raise OcppError("station handles CALL here")
        _, mid, action, pl = m
        if action == "SetChargingProfile":
            ok, reason = validate_profile(pl.get("evseId", -1), pl.get("chargingProfile", {}), self.transactions) if isinstance(pl.get("chargingProfile"), dict) else (False, "FormatViolation")
            if reason == "FormatViolation":
                return call_error(mid, "FormationViolation", "bad SetChargingProfile payload")
            evse = pl["evseId"]
            if evse != 0 and evse not in self.evse_max_w:
                return call_result(mid, {"status": "Rejected", "statusInfo": {"reasonCode": "UnknownEVSE"}})
            if not ok:
                return call_result(mid, {"status": "Rejected", "statusInfo": {"reasonCode": reason}})
            p = pl["chargingProfile"]
            self.profiles[(evse, p["chargingProfilePurpose"], p["stackLevel"])] = (p, now)
            return call_result(mid, {"status": "Accepted"})
        if action == "NotifyEVChargingNeeds":
            return call_result(mid, self.notify_needs(pl))
        if action == "GetCompositeSchedule":
            evse, dur = pl["evseId"], pl["duration"]
            return call_result(mid, {"status": "Accepted", "schedule": self.composite_schedule(evse, now, dur, pl.get("chargingRateUnit", "W"))})
        return call_error(mid, "NotImplemented", action)

    def notify_needs(self, pl: dict) -> dict:
        try:
            evse = pl["evseId"]; n = pl["chargingNeeds"]
            if evse not in self.evse_max_w or n["requestedEnergyTransfer"] not in ENERGY_TRANSFER:
                return {"status": "Rejected", "statusInfo": {"reasonCode": "InvalidValue"}}
            if n["requestedEnergyTransfer"] != "DC":
                ac = n["acChargingParameters"]
                if ac["energyAmount"] <= 0 or ac["evMinCurrent"] < 0 or ac["evMaxCurrent"] < ac["evMinCurrent"]:
                    return {"status": "Rejected", "statusInfo": {"reasonCode": "InvalidValue"}}
        except (KeyError, TypeError):
            return {"status": "Rejected", "statusInfo": {"reasonCode": "FormatViolation"}}
        self.needs[evse] = n
        return {"status": "Accepted"}

    def _start_of(self, p: dict, installed: datetime) -> datetime:
        s = p["chargingSchedule"][0]
        if p["chargingProfileKind"] == "Absolute":
            return datetime.fromisoformat(s["startSchedule"])
        return installed                                                 # Relative: starts when installed (transaction start in a real station)

    def _limit_at(self, evse: int, purposes: tuple[str, ...], t: datetime) -> float | None:
        keys = sorted([k for k in self.profiles if k[0] == evse and k[1] in purposes], key=lambda k: -k[2])
        for k in keys:
            p, inst = self.profiles[k]; s = p["chargingSchedule"][0]; t0 = self._start_of(p, inst); el = (t - t0).total_seconds()
            if el < 0 or ("duration" in s and el >= s["duration"]):
                continue
            lim = None
            for per in s["chargingSchedulePeriod"]:
                if el >= per["startPeriod"]:
                    lim = self._w(per["limit"], s["chargingRateUnit"])
            if lim is not None:
                return lim
        return None

    def limit_w(self, evse: int, t: datetime) -> float:
        lims = [self.evse_max_w[evse]]
        for pur in (("ChargingStationExternalConstraints",), ("ChargingStationMaxProfile",)):
            x = self._limit_at(0, pur, t)
            if x is not None:
                lims.append(x)
        tx = self._limit_at(evse, ("TxProfile",), t)
        if tx is None:
            tx = self._limit_at(evse, ("TxDefaultProfile",), t)
        if tx is not None:
            lims.append(tx)
        return min(lims)

    def composite_schedule(self, evse: int, start: datetime, duration_s: int, unit: str = "W", step_s: int = 60) -> dict:
        per = []; last = None
        for k in range(0, duration_s, step_s):
            w = self.limit_w(evse, start + timedelta(seconds=k))
            val = w if unit == "W" else w / (self.voltage_v * self.phases)
            if last is None or abs(val - last) > 1e-9:
                per.append({"startPeriod": k, "limit": round(val, 3)}); last = val
        return {"evseId": evse, "duration": duration_s, "scheduleStart": start.isoformat(), "chargingRateUnit": unit, "chargingSchedulePeriod": per}
