"""Protection latency budget: does the automatic islanding / load-shedding chain fit inside the time a real grid code allows?
Stages: measurement (PMU/relay window) + communication + decision + breaker operating time. The decision stage is MEASURED (``time.perf_counter``) on the real
``CascadeGuard`` code, the others come from the grid-code YAML (breaker) and the link model, so a regression that makes the decision slow fails a test."""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class Budget:
    measurement_ms: float
    comms_ms: float
    decision_ms: float
    breaker_ms: float

    @property
    def total_ms(self) -> float:
        return self.measurement_ms + self.comms_ms + self.decision_ms + self.breaker_ms


LINK_MS = {"fibre_wan": 10.0, "microwave": 15.0, "cellular_4g": 60.0, "satellite": 600.0}


def measure_decision_ms(fn, repeats: int = 200) -> float:
    """Worst-case (p99) wall time of one decision call, in ms."""
    ts = []
    for _ in range(repeats):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000.0)
    ts.sort()
    return ts[int(0.99 * (len(ts) - 1))]


def check(budget: Budget, limit_ms: float, label: str) -> dict:
    return {"label": label, "total_ms": budget.total_ms, "limit_ms": limit_ms, "ok": budget.total_ms <= limit_ms, "margin_ms": limit_ms - budget.total_ms, "stages": budget.__dict__}


def islanding_budget(gc, decision_ms: float, link: str = "fibre_wan", measurement_ms: float = 20.0) -> Budget:
    return Budget(measurement_ms, LINK_MS[link], decision_ms, gc.breaker_operating_ms)
