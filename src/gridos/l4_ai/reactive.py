"""Reactive-power compensation: switched capacitor banks and a continuous (STATCOM-like) source (design note: low power factor).

Honest numbers: the target power factor is 0.95-0.99 lagging, not 1.0 (a bank that overshoots makes the factor leading and raises the voltage);
capacitor banks switch in whole steps, need a discharge time before re-energising (default 60 s, IEEE 18 practice) and are limited in operations per day;
a STATCOM is continuous and fast but its response is set by its converter (ms), not by this software step. Compensation cuts the technical loss
(proportional to I^2 = (P^2+Q^2)/V^2) and frees capacity; it does not recover stolen energy. A resonance check warns when the bank and the system
short-circuit level put a parallel resonance near a characteristic harmonic (h = sqrt(Ssc / Qc)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def pf(p_kw: float, q_kvar: float) -> float:
    s = math.hypot(p_kw, q_kvar)
    return 1.0 if s == 0 else p_kw / s


def kvar_needed(p_kw: float, q_kvar: float, target_pf: float) -> float:
    return max(q_kvar - p_kw * math.tan(math.acos(target_pf)), 0.0)


def loss_ratio(p_kw: float, q_before: float, q_after: float) -> float:
    """Technical-loss after / before for the same P (loss ~ P^2 + Q^2 at fixed voltage)."""
    return (p_kw ** 2 + q_after ** 2) / (p_kw ** 2 + q_before ** 2)


def resonance_order(ssc_kva: float, qc_kvar: float) -> float:
    return math.sqrt(ssc_kva / qc_kvar) if qc_kvar > 0 else float("inf")


@dataclass
class BankController:
    step_kvar: float = 50.0
    n_steps: int = 6
    target_pf: float = 0.97
    deadband_kvar: float = 30.0
    discharge_s: float = 60.0
    max_ops_per_day: int = 100
    steps_on: int = 0
    last_off_s: float = -1e9
    ops: int = 0
    log: list = field(default_factory=list)

    @property
    def qc(self) -> float:
        return self.steps_on * self.step_kvar

    def update(self, t: float, p_kw: float, q_load_kvar: float) -> dict:
        net_q = q_load_kvar - self.qc
        want = kvar_needed(p_kw, q_load_kvar, self.target_pf)
        # smallest number of steps that reaches the target, but never more than the load's own reactive demand (never leading)
        steps_want = min(self.n_steps, math.ceil(want / self.step_kvar - 1e-9), int(q_load_kvar // self.step_kvar))
        if abs(steps_want - self.steps_on) * self.step_kvar > self.deadband_kvar - 1e-9 or (steps_want == 0 and self.steps_on > 0 and want < self.deadband_kvar):
            if steps_want > self.steps_on:
                if t - self.last_off_s >= self.discharge_s and self.ops < self.max_ops_per_day:
                    self.steps_on += 1; self.ops += 1; self.log.append((t, "on", self.steps_on))
            elif steps_want < self.steps_on:
                self.steps_on -= 1; self.ops += 1; self.last_off_s = t; self.log.append((t, "off", self.steps_on))
        net_q = q_load_kvar - self.qc
        return {"qc_kvar": self.qc, "pf": pf(p_kw, net_q), "leading": net_q < 0}


def statcom_setpoint(q_load_kvar: float, p_kw: float, rating_kvar: float, target_pf: float = 0.99) -> float:
    return min(kvar_needed(p_kw, q_load_kvar, target_pf), rating_kvar)
