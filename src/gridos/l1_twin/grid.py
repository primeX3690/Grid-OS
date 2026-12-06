"""Layer 1 — multi-area grid twin with typed interconnectors (AC / HVDC)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .area import Area


@dataclass
class Tie:
    """Interconnector between two areas. Different nominal frequencies
    (e.g. 50 Hz <-> 60 Hz) are only legal over HVDC / back-to-back."""
    a: str
    b: str
    capacity_mw: float
    kind: str = "AC"                   # "AC" | "HVDC"
    length_km: float = 100.0
    loss_per_100km: float = 0.010      # AC line loss fraction per 100 km
    converter_loss: float = 0.007      # per converter station (HVDC)
    hvdc_line_loss_per_100km: float = 0.0035
    hypothetical: bool = False         # proposed / non-existing corridor

    def efficiency(self) -> float:
        if self.kind == "HVDC":
            line = 1.0 - self.hvdc_line_loss_per_100km * self.length_km / 100.0
            return (1.0 - self.converter_loss) ** 2 * line
        return 1.0 - self.loss_per_100km * self.length_km / 100.0


@dataclass
class GridTwin:
    areas: dict[str, Area] = field(default_factory=dict)
    ties: list[Tie] = field(default_factory=list)

    def add_area(self, area: Area) -> Area:
        self.areas[area.name] = area
        return area

    def add_tie(self, tie: Tie) -> Tie:
        for n in (tie.a, tie.b):
            if n not in self.areas:
                raise KeyError(f"unknown area {n}")
        fa, fb = self.areas[tie.a].f_nom, self.areas[tie.b].f_nom
        if abs(fa - fb) > 1e-9 and tie.kind != "HVDC":
            raise ValueError(f"{tie.a}({fa}Hz)<->{tie.b}({fb}Hz) requires an HVDC/back-to-back tie")
        self.ties.append(tie)
        return tie

    def step(self, dt: float) -> None:
        for a in self.areas.values():
            a.step(dt)

    def snapshot(self) -> dict:
        return {n: a.snapshot() for n, a in self.areas.items()}
