"""Layer 1 — aggregated single-frequency area model (swing equation).

An *Area* is a synchronous island/microgrid/national grid with one frequency.
Physics: 2*E_k/f0 * df/dt = P_gen + P_bat + P_tie - P_load(f)
where E_k [MW*s] is kinetic energy of online synchronous machines plus
grid-forming battery virtual inertia plus controller-injected synthetic inertia.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

from dataclasses import dataclass, field

from .components import Battery, Generator, LoadBlock


@dataclass
class Area:
    name: str
    f_nom: float = _dc_field(default_factory=nominal_frequency)
    load_damping: float = 1.5         # %load / %freq
    generators: list[Generator] = field(default_factory=list)
    batteries: list[Battery] = field(default_factory=list)
    loads: list[LoadBlock] = field(default_factory=list)
    f: float = 0.0
    rocof: float = 0.0
    energized: bool = True
    tie_import_mw: float = 0.0        # net scheduled import (+) / export (-)
    synthetic_inertia_mws: float = 0.0  # injected by L4 controller (as MW*s)
    loss_mw: float = 0.0              # network losses attributed to this area (from power-flow coupling)
    t: float = 0.0

    def __post_init__(self) -> None:
        if self.energized and self.f == 0.0:
            self.f = self.f_nom

    @property
    def df_pu(self) -> float:
        return (self.f - self.f_nom) / self.f_nom

    @property
    def kinetic_energy(self) -> float:
        ek = sum(g.inertia_h * g.p_max for g in self.generators if g.online and g.synchronous)
        ek += sum(b.gfm_inertia_h * b.p_max for b in self.batteries if b.grid_forming)
        ek += self.synthetic_inertia_mws
        return max(ek, 1.0)

    @property
    def generation_mw(self) -> float:
        return sum(g.p for g in self.generators) + sum(b.p for b in self.batteries)

    @property
    def demand_mw(self) -> float:
        return sum(l.demand(self.df_pu, self.load_damping) for l in self.loads)

    @property
    def load_mw(self) -> float:
        return self.demand_mw + (self.loss_mw if self.energized else 0.0)

    @property
    def nominal_load_mw(self) -> float:
        return sum(l.p_mw for l in self.loads if l.connected)

    @property
    def total_load_mw(self) -> float:
        return sum(l.p_mw for l in self.loads)

    @property
    def renewable_share(self) -> float:
        gen = sum(g.p for g in self.generators)
        ren = sum(g.p for g in self.generators if g.kind.renewable)
        return ren / gen if gen > 0 else 0.0

    def blackout(self) -> None:
        self.energized = False
        self.f = 0.0
        self.rocof = 0.0
        self.synthetic_inertia_mws = 0.0
        for g in self.generators:
            g.online = False
            g.p = 0.0
        for b in self.batteries:
            b.p = 0.0
            b.grid_forming = False
        for l in self.loads:
            l.connected = False

    def trip_generator(self, name: str) -> float:
        g = next(g for g in self.generators if g.name == name)
        lost = g.p
        g.online = False
        g.p = 0.0
        return lost

    def step(self, dt: float) -> None:
        self.t += dt
        if not self.energized:
            return
        no_source = not any(g.online and g.synchronous for g in self.generators) and not any(b.grid_forming for b in self.batteries)
        if no_source or abs(self.f - self.f_nom) > 0.1 * self.f_nom:
            self.blackout()                 # no voltage/frequency source, or protection trip beyond +-10 %
            self.events_log = getattr(self, "events_log", []) + [(round(self.t, 2), "BLACKOUT")]
            return
        df_pu = self.df_pu
        for g in self.generators:
            g.step(dt, df_pu, self.f_nom)
        for b in self.batteries:
            b.step(dt)
        d_p = self.generation_mw + self.tie_import_mw - self.load_mw
        self.rocof = self.f_nom * d_p / (2.0 * self.kinetic_energy)
        self.f += self.rocof * dt

    def snapshot(self) -> dict:
        return {
            "area": self.name, "t": round(self.t, 3), "f_hz": round(self.f, 4),
            "rocof_hz_s": round(self.rocof, 4), "gen_mw": round(self.generation_mw, 2),
            "load_mw": round(self.load_mw, 2), "tie_mw": round(self.tie_import_mw, 2),
            "energized": self.energized, "kinetic_mws": round(self.kinetic_energy, 1),
            "renewable_share": round(self.renewable_share, 3),
        }
