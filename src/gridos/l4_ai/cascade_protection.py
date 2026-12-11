"""Layer 3 — Cascade Protection Algorithm: S_t -> A_x -> dynamic rerouting execution.

    S_t  (state vector: f, RoCoF, per-line VCPI, predicted phase deviation)
      -> A_x (AnomalyTrigger: RoCoF / band / VCPI / phase)
        -> execution, chosen by trigger type:
             ROCOF  INSTANT : estimate the lost power from the RoCoF (dP = 2 Ek RoCoF / f0), cover it with
                              storage headroom, shed the rest by priority (protected classes last / never)
             BAND, PHASE    : bypass the corridor (DynamicRerouter); if traffic cannot all be re-served,
                              split the stressed sector off (IslandingPlanner)
             VCPI  ACT      : relieve the line by shedding enough to bring its index back to ``vcpi_target``

Every action carries the software decision time.  Nothing here trips a breaker: actions are commands for the
kinetic loop (l4_ai/kinetic.py), which is where the latency budget against real relays is stated.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

import time
from dataclasses import dataclass, field

from .anomaly_trigger import AnomalyTrigger, Trigger, TriggerConfig
from .islanding import IslandingPlanner, ZoneNet
from .priority_sched import DEFAULT_CLASSES, plan_shed
from .rerouting import DynamicRerouter, RerouteResult


@dataclass
class StateVector:
    t: float
    f_hz: float
    rocof_hz_s: float = 0.0
    quality: float = 1.0
    vcpi: dict = field(default_factory=dict)             # line name -> index
    angle_dev_deg: dict = field(default_factory=dict)    # "a-b" -> predicted deviation
    predicted: dict = field(default_factory=dict)        # PhaseTracker.predict(30 s)


@dataclass
class ProtectionContext:
    loads_mw: dict = field(default_factory=dict)         # class -> MW (for shedding)
    ek_mws: float = 3000.0                               # kinetic energy of the area (MW*s)
    f_nom: float = _dc_field(default_factory=nominal_frequency)
    storage_headroom_mw: float = 0.0
    packets: list = field(default_factory=list)
    surplus: dict = field(default_factory=dict)
    zone_net: ZoneNet | None = None
    stressed_zones: set = field(default_factory=set)
    line_flow_mw: dict = field(default_factory=dict)     # VCPI line name -> received MVA
    vcpi_target: float = 0.6
    edge_of: dict = field(default_factory=dict)          # trigger.where -> (a, b) corridor


@dataclass
class Action:
    t: float
    trigger: Trigger
    kind: str                       # SHED | CURTAIL | REROUTE | ISLAND | ESCALATED | NONE
    detail: object = None
    mw: float = 0.0
    decision_ms: float = 0.0
    ok: bool = True


class CascadeProtectionEngine:
    def __init__(self, cfg: TriggerConfig | None = None, rerouter: DynamicRerouter | None = None, cooldown_s: float = 1.0,
                 classes: dict | None = None):
        self.trig = AnomalyTrigger(cfg)
        self.rerouter, self.cooldown_s = rerouter, cooldown_s
        self.classes = classes or DEFAULT_CLASSES
        self.log: list[Action] = []
        self._last: dict = {}

    def step(self, sv: StateVector, ctx: ProtectionContext) -> list[Action]:
        t0 = time.perf_counter()
        trigs = self.trig.update_frequency(sv.t, sv.f_hz, "area", sv.quality)
        trigs += self.trig.update_phase(sv.t, sv.angle_dev_deg)
        trigs += self.trig.update_vcpi_values(sv.t, sv.vcpi)
        acts = []
        for tr in trigs:
            if tr.level != "ACT":
                continue
            key = (tr.kind, tr.where)
            if sv.t - self._last.get(key, -1e9) < self.cooldown_s:
                continue
            self._last[key] = sv.t
            a = self._execute(tr, sv, ctx)
            a.decision_ms = (time.perf_counter() - t0) * 1000.0
            acts.append(a)
            self.log.append(a)
        return acts

    # ------------------------------------------------------------------ execution
    def _execute(self, tr: Trigger, sv: StateVector, ctx: ProtectionContext) -> Action:
        if tr.kind == "ROCOF":
            dp = 2.0 * ctx.ek_mws * abs(tr.value) / ctx.f_nom
            if tr.value > 0:
                return Action(sv.t, tr, "CURTAIL", None, dp)
            plan = plan_shed(ctx.loads_mw, dp, self.classes, ctx.storage_headroom_mw)
            return Action(sv.t, tr, "SHED", plan, plan.shed_mw, ok=plan.feasible)
        if tr.kind in ("BAND", "PHASE"):
            return self._reroute_or_island(tr, sv, ctx)
        if tr.kind == "VCPI":
            s_r = ctx.line_flow_mw.get(tr.where, 0.0)
            need = max(s_r * (1.0 - ctx.vcpi_target / max(tr.value, 1e-9)), 0.0)
            plan = plan_shed(ctx.loads_mw, need, self.classes, ctx.storage_headroom_mw)
            return Action(sv.t, tr, "SHED", plan, plan.shed_mw, ok=plan.feasible)
        return Action(sv.t, tr, "NONE")

    def _reroute_or_island(self, tr: Trigger, sv: StateVector, ctx: ProtectionContext) -> Action:
        edge = ctx.edge_of.get(tr.where)
        if edge is None and "-" in tr.where:
            a, b = tr.where.split("-", 1)
            edge = (a, b)
        if self.rerouter is not None and edge is not None and ctx.packets:
            rr: RerouteResult = self.rerouter.bypass(ctx.packets, ctx.surplus, [edge])
            if rr.fully_served:
                return Action(sv.t, tr, "REROUTE", rr, rr.after.delivered_mw)
            if ctx.zone_net is not None and ctx.stressed_zones:
                plan = IslandingPlanner(ctx.zone_net, self.classes).plan(set(ctx.stressed_zones))
                return Action(sv.t, tr, "ISLAND", plan, plan.island_deficit_mw, ok=plan.feasible)
            return Action(sv.t, tr, "ESCALATED", rr, sum(rr.after.unmet.values()), ok=False)
        if ctx.zone_net is not None and ctx.stressed_zones:
            plan = IslandingPlanner(ctx.zone_net, self.classes).plan(set(ctx.stressed_zones))
            return Action(sv.t, tr, "ISLAND", plan, plan.island_deficit_mw, ok=plan.feasible)
        return Action(sv.t, tr, "ESCALATED", None, 0.0, ok=False)
