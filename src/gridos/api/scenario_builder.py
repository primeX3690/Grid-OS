"""Scenario builder for the v2 API: a validated JSON description -> MultiAreaSystem + edge agents + timed events, run as a frame generator.

Limits (denial-of-service guard): <= 6 areas, <= 12 units per area, <= 10 ties, <= 4 HVDC links, <= 200 events, duration <= 600 s, dt in [0.01, 0.2] s.
All numbers are checked; unknown fields are rejected.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gridos.common.types import GenKind, Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Battery, Generator, LoadBlock
from gridos.l1_twin.hvdc import HVDCController, HVDCLink
from gridos.l1_twin.multiarea import MultiAreaSystem
from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.sim.scenarios import merit_order_dispatch

KIND_DEFAULTS = {"hydro": dict(inertia_h=3.0, tg=4.0, ramp_mw_s=0.05, cost=3), "gas": dict(inertia_h=4.0, tg=6.0, ramp_mw_s=0.03, cost=55),
                 "thermal": dict(inertia_h=5.0, tg=8.0, ramp_mw_s=0.01, cost=35), "nuclear": dict(inertia_h=6.0, tg=10.0, ramp_mw_s=0.005, cost=10),
                 "solar": dict(inertia_h=0.0, tg=1.0, ramp_mw_s=0.02, cost=0), "wind": dict(inertia_h=0.0, tg=1.0, ramp_mw_s=0.015, cost=0)}


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UnitSpec(_M):
    name: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$")
    kind: Literal["hydro", "gas", "thermal", "nuclear", "solar", "wind"] = "gas"
    mw: float = Field(gt=0, le=5000)
    avail: float = Field(default=1.0, gt=0, le=1.0)


class AreaSpec(_M):
    name: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$")
    f_nom: Literal[50.0, 60.0] = Field(default_factory=nominal_frequency)
    load_mw: float = Field(gt=0, le=20000)
    units: list[UnitSpec] = Field(min_length=1, max_length=12)
    battery_mw: float = Field(default=0.0, ge=0, le=2000)
    agent: bool = True


class TieSpec(_M):
    a: str
    b: str
    stiffness_mw_rad: float = Field(default=300.0, gt=1, le=100000)
    initial_flow_mw: float = Field(default=0.0, ge=-100000, le=100000)


class HvdcSpec(_M):
    from_area: str
    to_area: str
    rating_mw: float = Field(default=300.0, gt=0, le=10000)
    order_mw: float = Field(default=0.0, ge=-10000, le=10000)
    mode: Literal["CONST_P", "FREQ_SUPPORT"] = "CONST_P"
    droop_mw_per_pu: float = Field(default=0.0, ge=0, le=1e6)


class EventSpec(_M):
    t: float = Field(ge=0, le=600)
    type: Literal["unit_trip", "load_step", "tie_trip", "hvdc_order", "renewable_drop"]
    area: str | None = None
    unit: str | None = None
    mw: float | None = Field(default=None, ge=-20000, le=20000)
    a: str | None = None
    b: str | None = None
    link: int | None = Field(default=None, ge=0, le=3)
    factor: float | None = Field(default=None, ge=0, le=1.0)

    @model_validator(mode="after")
    def _need(self):
        need = {"unit_trip": ("area", "unit"), "load_step": ("area", "mw"), "tie_trip": ("a", "b"), "hvdc_order": ("link", "mw"), "renewable_drop": ("area", "factor")}[self.type]
        miss = [n for n in need if getattr(self, n) is None]
        if miss:
            raise ValueError(f"event '{self.type}' needs {miss}")
        return self


class ScenarioSpec(_M):
    name: str = Field(default="scenario", max_length=64)
    duration_s: float = Field(default=30.0, gt=0, le=600)
    dt: float = Field(default=0.02, ge=0.01, le=0.2)
    areas: list[AreaSpec] = Field(min_length=1, max_length=6)
    ties: list[TieSpec] = Field(default_factory=list, max_length=10)
    hvdc: list[HvdcSpec] = Field(default_factory=list, max_length=4)
    events: list[EventSpec] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def _consistent(self):
        names = [a.name for a in self.areas]
        if len(set(names)) != len(names):
            raise ValueError("area names must be unique")
        for a in self.areas:
            if len({u.name for u in a.units}) != len(a.units):
                raise ValueError(f"unit names in {a.name} must be unique")
            cap = sum(u.mw * u.avail for u in a.units)
            if cap < 1.02 * a.load_mw:
                raise ValueError(f"area {a.name}: available capacity {cap:.0f} MW is below 102 % of the load {a.load_mw:.0f} MW")
        fn = {a.name: a.f_nom for a in self.areas}
        for t in self.ties:
            if t.a not in fn or t.b not in fn or t.a == t.b:
                raise ValueError("tie references unknown or identical areas")
            if fn[t.a] != fn[t.b]:
                raise ValueError("AC ties need equal nominal frequency; use an HVDC link between 50 and 60 Hz areas")
            if abs(t.initial_flow_mw) > t.stiffness_mw_rad:
                raise ValueError("tie initial flow exceeds its stiffness")
        for h in self.hvdc:
            if h.from_area not in fn or h.to_area not in fn or h.from_area == h.to_area:
                raise ValueError("HVDC link references unknown or identical areas")
        for e in self.events:
            if e.area is not None and e.area not in fn:
                raise ValueError(f"event area {e.area} unknown")
            if e.type == "hvdc_order" and (e.link is None or e.link >= len(self.hvdc)):
                raise ValueError("hvdc_order refers to a missing link")
            if e.type == "tie_trip" and not any({t.a, t.b} == {e.a, e.b} for t in self.ties):
                raise ValueError("tie_trip refers to a missing tie")
            if e.type == "unit_trip" and e.unit not in {u.name for a in self.areas if a.name == e.area for u in a.units}:
                raise ValueError(f"unit {e.unit} not in area {e.area}")
            if e.t > self.duration_s:
                raise ValueError("event after the end of the run")
        return self


TEMPLATE = {"name": "two-area unit loss", "duration_s": 30, "dt": 0.02,
            "areas": [{"name": "North", "load_mw": 400, "units": [{"name": "gas-1", "kind": "gas", "mw": 300}, {"name": "hydro-1", "kind": "hydro", "mw": 200}], "battery_mw": 40},
                      {"name": "South", "load_mw": 300, "units": [{"name": "coal-1", "kind": "thermal", "mw": 400}, {"name": "wind-1", "kind": "wind", "mw": 100, "avail": 0.6}]}],
            "ties": [{"a": "North", "b": "South", "stiffness_mw_rad": 400, "initial_flow_mw": 20}],
            "events": [{"t": 5, "type": "unit_trip", "area": "North", "unit": "gas-1"}]}


class Run:
    """A running scenario. `advance(frame_dt)` steps the model by frame_dt and returns one frame; `inject(event)` applies an event now."""

    def __init__(self, spec: ScenarioSpec):
        self.spec = spec
        areas: dict[str, Area] = {}
        export = {a.name: 0.0 for a in spec.areas}                    # scheduled exports so the starting dispatch is in balance
        for t in spec.ties:
            export[t.a] += t.initial_flow_mw; export[t.b] -= t.initial_flow_mw
        for h in spec.hvdc:
            export[h.from_area] += h.order_mw; export[h.to_area] -= h.order_mw * 0.98
        for a in spec.areas:
            ar = Area(a.name, f_nom=a.f_nom)
            for u in a.units:
                d = KIND_DEFAULTS[u.kind]
                ar.generators.append(Generator(u.name, GenKind(u.kind), u.mw, p_min=0.0, inertia_h=d["inertia_h"], droop_r=0.05, tg=d["tg"], ramp_mw_s=max(d["ramp_mw_s"] * u.mw, 0.5),
                                               marginal_cost=d["cost"], avail=u.avail))
            if a.battery_mw:
                ar.batteries.append(Battery(f"{a.name}-bess", e_cap_mwh=a.battery_mw * 2, p_max=a.battery_mw, soc=0.7))
            n = 10
            tiers = [Priority.CRITICAL] * 1 + [Priority.ESSENTIAL] * 2 + [Priority.NORMAL] * 5 + [Priority.DEFERRABLE] * 2
            ar.loads = [LoadBlock(f"{a.name}-L{i}", a.load_mw / n, tiers[i]) for i in range(n)]
            merit_order_dispatch(ar, a.load_mw + export[a.name])
            for g in ar.generators:
                g.p = g.p_set if g.synchronous else g.p_max * g.avail * g.curtail
            areas[a.name] = ar
        self.ms = MultiAreaSystem(areas)
        for t in spec.ties:
            self.ms.add_tie(t.a, t.b, t.stiffness_mw_rad, t.initial_flow_mw)
        self.links = [HVDCLink(f"dc{i}", h.from_area, h.to_area, rating_mw=h.rating_mw, p_order_mw=h.order_mw, mode=h.mode, droop_mw_per_pu=h.droop_mw_per_pu, emergency=False) for i, h in enumerate(spec.hvdc)]
        for L in self.links:
            L.p_actual = L.p_order_mw
        if self.links:
            self.ms.hvdc = HVDCController(self.links)
        self.agents = [EdgeAgent(areas[a.name], secondary=False, synthetic_inertia=bool(a.battery_mw)) for a in spec.areas if a.agent]
        self.pending = sorted(spec.events, key=lambda e: e.t)
        self.log: list = []
        self.nadir = {n: a.f for n, a in areas.items()}
        self.max_rocof = {n: 0.0 for n in areas}
        self.load0 = {n: a.total_load_mw for n, a in areas.items()}
        self._f_prev = {n: a.f for n, a in areas.items()}
        self.done = False

    @property
    def t(self) -> float:
        return self.ms.t

    def inject(self, e: EventSpec) -> str:
        a = self.ms.areas.get(e.area) if e.area else None
        if e.type == "unit_trip":
            lost = a.trip_generator(e.unit)
            msg = f"{e.unit} tripped in {e.area} ({lost:.0f} MW)"
        elif e.type == "load_step":
            tot = sum(b.p_mw for b in a.loads) or 1.0
            for b in a.loads:
                b.p_mw = max(0.0, b.p_mw * (1 + e.mw / tot))
            msg = f"load in {e.area} changed by {e.mw:+.0f} MW"
        elif e.type == "tie_trip":
            for t in self.ms.ties:
                if {t.a, t.b} == {e.a, e.b}:
                    t.in_service = False
            msg = f"tie {e.a}-{e.b} tripped"
        elif e.type == "hvdc_order":
            L = self.links[e.link]
            L.p_order_mw = max(-L.rating_mw, min(L.rating_mw, e.mw))
            msg = f"HVDC {e.link} ordered to {L.p_order_mw:+.0f} MW"
        else:
            for g in a.generators:
                if not g.synchronous:
                    g.avail *= e.factor
            msg = f"renewables in {e.area} reduced to {e.factor:.0%}"
        self.log.append((round(self.t, 2), e.type, msg))
        return msg

    def advance(self, frame_dt: float) -> dict:
        end = min(self.t + frame_dt, self.spec.duration_s)
        dt = self.spec.dt
        while self.t < end - 1e-9:
            while self.pending and self.pending[0].t <= self.t + 1e-9:
                self.inject(self.pending.pop(0))
            for ag in self.agents:
                ag.step(dt)
            self.ms.step(dt)
            for n, a in self.ms.areas.items():
                self.nadir[n] = min(self.nadir[n], a.f)
                self.max_rocof[n] = max(self.max_rocof[n], abs(a.f - self._f_prev[n]) / dt)
                self._f_prev[n] = a.f
        self.done = self.t >= self.spec.duration_s - 1e-9
        return self.frame()

    def frame(self) -> dict:
        ms = self.ms
        return {"type": "frame", "t": round(self.t, 3), "f_hz": {n: round(a.f, 4) for n, a in ms.areas.items()},
                "gen_mw": {n: round(sum(g.p for g in a.generators), 1) for n, a in ms.areas.items()},
                "served_mw": {n: round(a.demand_mw, 1) for n, a in ms.areas.items()},
                "ties_mw": [round(t.flow_mw, 1) for t in ms.ties], "hvdc_mw": [round(L.p_actual, 1) for L in self.links],
                "events": [e for e in self.log if e[0] >= round(self.t - 0.5, 2)][-3:]}

    def summary(self) -> dict:
        shed = {n: round(sum(b.p_mw for b in a.loads if not b.connected), 1) for n, a in self.ms.areas.items()}
        return {"type": "done", "t": round(self.t, 2), "nadir_hz": {n: round(v, 3) for n, v in self.nadir.items()}, "max_rocof_hz_s": {n: round(v, 3) for n, v in self.max_rocof.items()},
                "shed_mw": shed, "blackout": [n for n, a in self.ms.areas.items() if not a.energized], "events": self.log}


def run_to_end(spec: ScenarioSpec, sample_dt: float = 0.1, max_frames: int = 2000) -> dict:
    r = Run(spec)
    frames = []
    stride = max(1, int(round(spec.duration_s / sample_dt / max_frames)))
    i = 0
    while not r.done:
        f = r.advance(sample_dt)
        if i % stride == 0:
            frames.append(f)
        i += 1
    return {"frames": frames, "summary": r.summary()}
