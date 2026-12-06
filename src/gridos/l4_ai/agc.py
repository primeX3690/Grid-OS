"""Multi-area tie-line-bias AGC and secondary frequency restoration.

ACE_i = (P_export_i - P_export_scheduled_i) + B_i * (f_i - f_nom_i)
The IEGC operating band is exposed as a monitorable configuration; it is not a
substitute for the current operator-approved grid-code settings.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from gridos.l1_twin.area import Area


def natural_beta(area: Area) -> float:
    """Natural frequency response of an area in MW/Hz (governors + load damping)."""
    gov = sum(g.p_max / g.droop_r for g in area.generators if g.online and g.synchronous and g.droop_r > 0)
    return (gov + area.load_damping * area.demand_mw) / area.f_nom


def distribute(area: Area, inc: float) -> float:
    """Allocate an AGC increment proportionally to available synchronous-unit headroom."""
    gens = [g for g in area.generators if g.online and g.synchronous]
    weights = [max(g.p_max - g.p_set, 0.0) if inc > 0 else max(g.p_set - g.p_min, 0.0) for g in gens]
    total = sum(weights)
    if total <= 1e-9:
        return 0.0
    applied = min(inc, total) if inc > 0 else max(inc, -total)
    for g, weight in zip(gens, weights):
        g.p_set = min(max(g.p_set + applied * weight / total, g.p_min), g.p_max)
    return applied


@dataclass
class AGC:
    """Area control with governor primary response supplied by ``Area``/``Generator``.

    ``ki`` is the secondary integral gain in 1/s. Per-generator ``tg``,
    ``ramp_mw_s`` and ``governor_deadband_hz`` model turbine-governor dynamics.
    """

    ki: float = 0.05
    sched_export: dict[str, float] = field(default_factory=dict)
    beta: dict[str, float] = field(default_factory=dict)
    ace: dict[str, float] = field(default_factory=dict)
    integral_mw: dict[str, float] = field(default_factory=dict)
    frequency_band_hz: tuple[float, float] = (49.90, 50.05)

    def __post_init__(self) -> None:
        if self.ki < 0:
            raise ValueError("ki must be non-negative")
        low, high = self.frequency_band_hz
        if low >= high:
            raise ValueError("frequency_band_hz must be an increasing pair")

    def bind(self, system) -> "AGC":
        for name, area in system.areas.items():
            self.sched_export[name] = system.export_mw(name)
            self.beta[name] = natural_beta(area)
            self.integral_mw.setdefault(name, 0.0)
        return self

    def frequency_status(self, system) -> dict[str, bool]:
        """Return whether each energized area's frequency is inside the configured band."""
        low, high = self.frequency_band_hz
        return {name: low <= area.f <= high for name, area in system.areas.items() if area.energized}

    def step(self, system, dt: float) -> None:
        if dt <= 0:
            raise ValueError("dt must be positive")
        if set(system.areas) - set(self.sched_export):
            raise RuntimeError("AGC must be bound to the multi-area system before stepping")
        for name, area in system.areas.items():
            if not area.energized:
                continue
            tie_error = system.export_mw(name) - self.sched_export[name]
            frequency_error = area.f - area.f_nom
            ace = tie_error + self.beta[name] * frequency_error
            self.ace[name] = ace
            # Integral action moves the dispatch reference; generator governor/turbine
            # lags, deadband and ramp limits determine the physical response.
            command = -self.ki * ace * dt
            applied = distribute(area, command)
            self.integral_mw[name] = self.integral_mw.get(name, 0.0) + applied
