"""Operation-mode interlock shared by canonical commands and field transports."""
from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict, dataclass
from math import isfinite

from gridos.config import OPERATION_MODES, OperationMode, deployment_operation_mode, validate_operation_mode

_log = logging.getLogger(__name__)


class CommandRejected(Exception):
    pass


@dataclass(frozen=True)
class SimulatedImpact:
    energy_saved_kwh: float = 0.0
    rate_inr_kwh: float = 0.0
    demand_penalty_avoided_inr: float = 0.0
    outage_probability_before: float | None = None
    outage_probability_after: float | None = None

    def __post_init__(self):
        costs = (self.energy_saved_kwh, self.rate_inr_kwh, self.demand_penalty_avoided_inr)
        if not all(isfinite(v) and v >= 0 for v in costs):
            raise ValueError("simulation cost inputs must be finite and nonnegative")
        p, q = self.outage_probability_before, self.outage_probability_after
        if not (p is q is None or p is not None and q is not None and 0 <= p <= 1 and 0 <= q <= 1):
            raise ValueError("supply both outage probabilities in [0, 1]")


@dataclass(frozen=True)
class ShadowActionRecommendation:
    operation_mode: OperationMode
    protocol: str
    action: str
    point: str
    value: object
    timestamp: float
    simulated_savings_inr: float | None
    simulated_avoided_outages: float | None


ShadowRecommendation = ShadowActionRecommendation


class OperationBlocked(CommandRejected):
    def __init__(self, recommendation: ShadowRecommendation):
        self.recommendation = recommendation
        super().__init__(f"{recommendation.operation_mode}: {recommendation.action} blocked at {recommendation.protocol}")


@dataclass(frozen=True)
class OperationInterlock:
    operation_mode: OperationMode = "SHADOW_READONLY"

    def __post_init__(self):
        validate_operation_mode(self.operation_mode)

    @classmethod
    def for_deployment(cls, mode: OperationMode | None = None) -> OperationInterlock:
        if mode is not None:
            validate_operation_mode(mode)
        if mode is None or "GRIDOS_OPERATION_MODE" in os.environ or os.environ.get("GRIDOS_CONFIG"):
            configured = deployment_operation_mode()
            if mode is None or OPERATION_MODES.index(configured) < OPERATION_MODES.index(mode):
                mode = configured
        return cls(mode)

    def check(self, protocol: str, action: str, point: str, value: object = None, *,
              ts: float | None = None, impact: SimulatedImpact | None = None) -> None:
        if self.operation_mode == "CLOSED_LOOP":
            return
        savings = outages = None
        if impact is not None:
            savings = impact.energy_saved_kwh * impact.rate_inr_kwh + impact.demand_penalty_avoided_inr
            if impact.outage_probability_before is not None and impact.outage_probability_after is not None:
                outages = impact.outage_probability_before - impact.outage_probability_after
        event = ShadowActionRecommendation(self.operation_mode, protocol, action, point, value,
                                     time.time() if ts is None else ts, savings, outages)
        _log.warning("ShadowActionRecommendation %s", asdict(event),
                     extra={"shadow_recommendation": event, "shadow_action_recommendation": event})
        raise OperationBlocked(event)
