"""Layer 4 — priority-based load shedding and smart scheduling (LP).

Sector classes carry a *protection level*.  Protected classes (hospitals, defence, data centres,
heavy industry by default) are never curtailed by the optimiser: if the requirement cannot be met
from the sheddable classes the optimiser reports the shortfall (``unmet_mw``) instead of silently
cutting a protected load.  Policy owners can change ``protected`` per class.

Each sheddable class offers *graded states*: a low-power state (e.g. residential at 85 % through
voltage reduction / thermostat setback) is far cheaper to the customer than disconnection, so the LP
uses the low-power tiers first and rotating disconnection only when needed.  Tiers are
(max fraction of the class's load, cost per MW).  Defaults are illustrative, not utility data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from gridos.common.types import Priority


@dataclass(frozen=True)
class SectorClass:
    name: str
    priority: Priority
    protected: bool = False
    # (fraction of the class load available in this tier, cost per MW curtailed in this tier)
    tiers: tuple = ((0.15, 1.0), (0.35, 4.0))      # low-power state, then rotating disconnection

    def max_fraction(self) -> float:
        return 0.0 if self.protected else sum(f for f, _ in self.tiers)


DEFAULT_CLASSES: dict[str, SectorClass] = {
    "hospital":       SectorClass("hospital", Priority.CRITICAL, True, ()),
    "defence":        SectorClass("defence", Priority.CRITICAL, True, ()),
    "data_center":    SectorClass("data_center", Priority.CRITICAL, True, ()),
    "heavy_industry": SectorClass("heavy_industry", Priority.ESSENTIAL, True, ()),
    "transport":      SectorClass("transport", Priority.ESSENTIAL, False, ((0.05, 20.0), (0.15, 60.0))),
    "commercial":     SectorClass("commercial", Priority.NORMAL, False, ((0.10, 3.0), (0.40, 10.0))),
    "residential":    SectorClass("residential", Priority.NORMAL, False, ((0.15, 1.0), (0.45, 4.0))),
    "ev_flexible":    SectorClass("ev_flexible", Priority.DEFERRABLE, False, ((1.0, 0.2),)),
}


@dataclass
class ShedPlan:
    required_mw: float
    shed_mw: float
    unmet_mw: float
    by_class: dict[str, float]
    by_tier: dict[tuple, float]
    protected_curtailed_mw: float = 0.0
    cost: float = 0.0

    @property
    def feasible(self) -> bool:
        return self.unmet_mw <= 1e-6


def plan_shed(loads_mw: dict[str, float], required_mw: float,
              classes: dict[str, SectorClass] | None = None, headroom_mw: float = 0.0) -> ShedPlan:
    """Minimise customer cost of curtailing ``required_mw`` (less ``headroom_mw`` already available).

    loads_mw: class name -> connected load.  Unknown names are treated as NORMAL, sheddable.
    """
    cls = classes or DEFAULT_CLASSES
    need = max(required_mw - headroom_mw, 0.0)
    cols, cost, ub = [], [], []
    for name, p in loads_mw.items():
        c = cls.get(name) or SectorClass(name, Priority.NORMAL)
        for ti, (frac, cst) in enumerate(c.tiers if not c.protected else ()):
            cols.append((name, ti)); cost.append(cst); ub.append(frac * p)
    if need <= 1e-9:
        return ShedPlan(required_mw, 0.0, 0.0, {k: 0.0 for k in loads_mw}, {}, 0.0, 0.0)
    if not cols:
        return ShedPlan(required_mw, 0.0, need, {k: 0.0 for k in loads_mw}, {}, 0.0, 0.0)
    cap = float(sum(ub))
    target = min(need, cap)
    # a tiny priority tie-break keeps lower-priority classes first among equal-cost columns
    tb = [1e-6 * (3 - int((cls.get(n) or SectorClass(n, Priority.NORMAL)).priority)) for n, _ in cols]
    r = linprog(np.array(cost) + np.array(tb), A_eq=np.ones((1, len(cols))), b_eq=[target],
                bounds=[(0, u) for u in ub], method="highs")
    if not r.success:                                    # numerical corner: fall back to greedy by cost
        order = np.argsort(cost); x = np.zeros(len(cols)); left = target
        for i in order:
            x[i] = min(ub[i], left); left -= x[i]
    else:
        x = r.x
    by_class = {k: 0.0 for k in loads_mw}
    by_tier: dict[tuple, float] = {}
    for (n, ti), v in zip(cols, x):
        by_class[n] += float(v)
        if v > 1e-9:
            by_tier[(n, ti)] = float(v)
    shed = float(sum(by_class.values()))
    return ShedPlan(required_mw, shed, max(need - shed, 0.0), by_class, by_tier, 0.0,
                    float(np.dot(cost, x)))


@dataclass
class SchedulerState:
    classes: dict = field(default_factory=lambda: dict(DEFAULT_CLASSES))
    log: list = field(default_factory=list)


class PriorityScheduler:
    """Blackout-risk scheduler: given generation shortfall, return per-class setpoints (fraction served)."""

    def __init__(self, classes: dict[str, SectorClass] | None = None):
        self.s = SchedulerState(classes=dict(classes or DEFAULT_CLASSES))

    def schedule(self, loads_mw: dict[str, float], shortfall_mw: float, storage_headroom_mw: float = 0.0) -> dict:
        plan = plan_shed(loads_mw, shortfall_mw, self.s.classes, storage_headroom_mw)
        served = {k: (1.0 - plan.by_class[k] / v if v > 0 else 1.0) for k, v in loads_mw.items()}
        out = {"plan": plan, "served_fraction": served,
               "low_power_mw": sum(v for (n, ti), v in plan.by_tier.items() if ti == 0),
               "disconnected_mw": sum(v for (n, ti), v in plan.by_tier.items() if ti > 0)}
        self.s.log.append((shortfall_mw, plan.shed_mw, plan.unmet_mw))
        return out
