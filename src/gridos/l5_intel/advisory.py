"""Advisory-only outputs of layer 5 (V4: "Exchange, Not Control").

Layer 5 forecasts and recommends; it cannot dispatch. The type system carries that: a `ForecastAdvisory` is a frozen, signed record with `executable = False`; the only way it can influence
the grid is for layer 4 to *acknowledge* it with an `Acknowledgement` signed by an L4/operator identity whose scope covers the advisory, after which `to_planning_targets` returns bounded
**planning-tier targets** (never set-points, never reflexes — see `l4_ai.tiers`). An unacknowledged, expired, out-of-scope or tampered advisory yields nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from gridos.l2_mesh.crypto import Identity, canonical, verify
from gridos.l4_ai.tiers import Plan


class AdvisoryOnly(Exception):
    pass


@dataclass(frozen=True)
class ForecastAdvisory:
    id: str
    kind: str                        # RE_FORECAST | DEMAND_FORECAST | STORAGE_HINT
    area: str
    horizon_h: float
    values: tuple[float, ...]        # MW series (forecast) or targets
    model: str
    created: float
    expires: float
    issuer: str
    sig: bytes = b""
    executable: ClassVar[bool] = False

    def body(self) -> bytes:
        return canonical({"id": self.id, "k": self.kind, "a": self.area, "h": self.horizon_h, "v": list(self.values), "m": self.model, "c": self.created, "e": self.expires, "i": self.issuer})


def sign_advisory(adv: ForecastAdvisory, l5: Identity) -> ForecastAdvisory:
    return ForecastAdvisory(**{**adv.__dict__, "sig": l5.sign(adv.body())})


@dataclass(frozen=True)
class Acknowledgement:
    advisory_id: str
    approver: str
    areas: tuple[str, ...]
    max_target_mw: float             # bound on any planning target derived from the advisory
    expires: float
    sig: bytes = b""

    def body(self) -> bytes:
        return canonical({"adv": self.advisory_id, "who": self.approver, "areas": list(self.areas), "max": self.max_target_mw, "exp": self.expires})


def acknowledge(ack: Acknowledgement, approver: Identity) -> Acknowledgement:
    return Acknowledgement(**{**ack.__dict__, "sig": approver.sign(ack.body())})


def dispatch(adv: ForecastAdvisory, *a, **k):
    raise AdvisoryOnly("layer-5 advisories cannot be dispatched; layer 4 must acknowledge them and derive planning targets")


def to_planning_targets(adv: ForecastAdvisory, ack: Acknowledgement | None, l5_public: bytes, approver_public: bytes, now: float) -> Plan:
    if ack is None:
        raise AdvisoryOnly("not acknowledged by layer 4 / an operator")
    if not verify(l5_public, adv.sig, adv.body()):
        raise AdvisoryOnly("advisory signature invalid (tampered or not from layer 5)")
    if not verify(approver_public, ack.sig, ack.body()):
        raise AdvisoryOnly("acknowledgement signature invalid")
    if ack.advisory_id != adv.id or adv.area not in ack.areas:
        raise AdvisoryOnly("acknowledgement does not cover this advisory/area")
    if now > min(adv.expires, ack.expires):
        raise AdvisoryOnly("advisory or acknowledgement expired")
    targets = {f"{adv.area}:h{i + 1}": max(-ack.max_target_mw, min(ack.max_target_mw, v)) for i, v in enumerate(adv.values)}
    return Plan(adv.horizon_h * 3600.0, targets)
