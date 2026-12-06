"""Layer 4 — real-time intelligent storage allocation (smart battery sync).

``StorageAllocator.allocate(gap_mw)`` closes a supply-demand gap (+ = need more supply, - = surplus to absorb) across
heterogeneous storage units (batteries, pumped hydro) in one pass:

* each unit offers headroom limited by its power rating, its state of charge and its ramp rate over the control step;
* the gap is shared by water-filling in proportion to SoC-weighted headroom, so units drain evenly and none hits its
  floor early; a unit that saturates passes its share to the others;
* the result reports the residual gap (what storage could not cover) — it is never hidden.

``StorageController`` applies this to an ``Area`` each control step, reading the area's own imbalance.
"""
from __future__ import annotations

from dataclasses import dataclass

from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Battery


@dataclass
class StorageUnit:
    name: str
    p_max_mw: float
    e_cap_mwh: float
    soc: float = 0.5
    soc_min: float = 0.05
    soc_max: float = 0.95
    ramp_mw_s: float = 1e9              # batteries ~ instant, pumped hydro tens of MW/s at best
    eff_rt: float = 0.85
    p_mw: float = 0.0                   # + discharge / - charge (current)
    battery: Battery | None = None      # bound physical model, if any

    @classmethod
    def from_battery(cls, b: Battery) -> "StorageUnit":
        return cls(b.name, b.p_max, b.e_cap_mwh, b.soc, b.soc_min, b.soc_max, 1e9, b.eff_rt, b.p, b)

    def up(self, dt: float) -> float:                       # extra discharge available this step
        if self.soc <= self.soc_min:
            return 0.0
        return max(min(self.p_max_mw, self.p_mw + self.ramp_mw_s * dt) - self.p_mw, 0.0)

    def down(self, dt: float) -> float:                     # extra charge available this step
        if self.soc >= self.soc_max:
            return 0.0
        return max(self.p_mw - max(-self.p_max_mw, self.p_mw - self.ramp_mw_s * dt), 0.0)


@dataclass
class Allocation:
    gap_mw: float
    set_mw: dict
    residual_mw: float

    @property
    def covered_mw(self) -> float:
        return self.gap_mw - self.residual_mw


class StorageAllocator:
    def __init__(self, units: list[StorageUnit]):
        self.units = units

    def allocate(self, gap_mw: float, dt: float = 0.1) -> Allocation:
        need = abs(gap_mw)
        sign = 1.0 if gap_mw >= 0 else -1.0
        cap, w = {}, {}
        for u in self.units:
            c = u.up(dt) if sign > 0 else u.down(dt)
            cap[u.name] = c
            room = (u.soc - u.soc_min) if sign > 0 else (u.soc_max - u.soc)
            w[u.name] = c * max(room, 1e-6)
        got = {u.name: 0.0 for u in self.units}
        active = {n for n, c in cap.items() if c > 1e-12}
        left = need
        while left > 1e-9 and active:                       # water-filling: saturated units drop out
            tw = sum(w[n] for n in active)
            share = {n: left * w[n] / tw for n in active}
            sat = {n for n in active if got[n] + share[n] >= cap[n] - 1e-12}
            if not sat:
                for n in active:
                    got[n] += share[n]
                left = 0.0
                break
            for n in sat:
                left -= cap[n] - got[n]
                got[n] = cap[n]
            active -= sat
        set_mw = {}
        for u in self.units:
            set_mw[u.name] = u.p_mw + sign * got[u.name]
        return Allocation(gap_mw, set_mw, max(left, 0.0) * sign)

    def apply(self, alloc: Allocation) -> None:
        for u in self.units:
            u.p_mw = alloc.set_mw[u.name]
            if u.battery is not None:
                u.battery.command(u.p_mw)


class StorageController:
    """Closes the area's own power gap with its batteries each control step."""

    def __init__(self, area: Area, deadband_mw: float = 0.5, gain: float = 1.0):
        self.area, self.deadband, self.gain = area, deadband_mw, gain
        self.alloc = StorageAllocator([StorageUnit.from_battery(b) for b in area.batteries])
        self.last: Allocation | None = None

    def step(self, dt: float) -> Allocation | None:
        a = self.area
        if not a.energized:
            return None
        others = sum(g.p for g in a.generators)
        gap = a.load_mw - others - a.tie_import_mw          # what batteries must deliver (+) or absorb (-)
        for u in self.alloc.units:
            if u.battery is not None:
                u.p_mw, u.soc = u.battery.p, u.battery.soc
        if abs(gap) < self.deadband:
            gap = 0.0
        # the allocator works on the change from the units' present output
        present = sum(u.p_mw for u in self.alloc.units)
        al = self.alloc.allocate(self.gain * (gap - present), dt)
        self.alloc.apply(al)
        self.last = al
        return al
