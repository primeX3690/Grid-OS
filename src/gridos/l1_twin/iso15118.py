"""Layer 1 - ISO 15118 charging-schedule exchange (the logic above the wire format): grid side PMax schedule, EV side plan, validation, and the AC message sequence checker.

In ISO 15118-2/-20 the charger sends the EV a schedule of maximum power over time (SAScheduleTuple / PMaxSchedule); the EV answers with the charging profile it will follow,
which must stay within PMax in every interval and deliver the energy by departure. This module implements exactly that exchange:
* ``pmax_schedule_from_ocpp201``: build the PMax schedule from the station's composite schedule (OCPP 2.0.1) so the grid operator's limit reaches the car
* ``ev_plan``: EV-side planner: choose the cheapest intervals (by a tariff series) within PMax and the EV's own limit to deliver ``energy_kwh`` before departure; shortfall reported, never hidden
* ``validate_profile``: reject any entry above PMax or after the schedule ends
* ``SequenceChecker``: allowed message order for an AC session (SessionSetup -> ServiceDiscovery -> PaymentServiceSelection -> [PaymentDetails] -> Authorization ->
  ChargeParameterDiscovery -> PowerDelivery(start) -> ChargingStatus* -> PowerDelivery(stop) -> SessionStop)
NOT implemented: EXI encoding, V2GTP framing, TLS 1.2/1.3 and the PKI (Plug & Charge certificates), DC messages, ISO 15118-20 bidirectional (V2G) services. This is the scheduling and
sequencing logic that sits above those layers; a certified stack (and ISO 15118 conformance testing) is still needed for a product.
"""
from __future__ import annotations

from dataclasses import dataclass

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
