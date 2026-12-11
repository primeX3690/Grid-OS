"""Where surplus energy goes when generation exceeds demand, and the pumped-storage mode change (design note: hydro dams, nuclear baseload).

* ``HydroUnit``: states GEN / SPIN / PUMP / STOP with the REAL transition times of a reversible pump-turbine (fixed-speed: tens of seconds to start,
  minutes to change mode; variable-speed: faster). A command returns the time at which the new mode is actually available, so a "milliseconds" claim cannot be
  met: the scheduler must start early using the forecast (``plan_pumping``).
* ``SurplusAllocator``: distributes a surplus among sinks (pumped storage, electrolyser, thermal storage, battery, dump load) by priority subject to each sink's
  power, ramp (MW per minute) and energy headroom; what is left is reported as curtailment. A dump load/braking resistor is the last resort and is the only sink
  fast enough for a sudden loss of export.
* Nuclear: GRID-OS never commands a reactor. A baseload unit is a fixed injection; ``plan_around_baseload`` says where its surplus goes and what the sinks must
  absorb if its export line trips (the unit's own protection acts first: turbine bypass/load rejection is plant-side).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# seconds
TRANSITIONS = {
    "fixed": {("STOP", "GEN"): 90, ("STOP", "PUMP"): 300, ("GEN", "PUMP"): 420, ("PUMP", "GEN"): 300, ("GEN", "STOP"): 120, ("PUMP", "STOP"): 180},
    "variable": {("STOP", "GEN"): 60, ("STOP", "PUMP"): 120, ("GEN", "PUMP"): 150, ("PUMP", "GEN"): 120, ("GEN", "STOP"): 90, ("PUMP", "STOP"): 90},
}


@dataclass
class HydroUnit:
    name: str
    mw: float = 150.0
    kind: str = "fixed"
    mode: str = "GEN"
    target: str = "GEN"
    ready_at: float = 0.0
    log: list = field(default_factory=list)

    def command(self, to: str, t: float) -> float:
        """Request a mode; returns the absolute time at which it is in effect. Commands during a transition wait for it to finish."""
        start = max(t, self.ready_at)
        if to == self.target:
            return self.ready_at
        d = TRANSITIONS[self.kind].get((self.target, to))
        if d is None:
            raise ValueError(f"no transition {self.target} -> {to}")
        self.target = to; self.ready_at = start + d; self.log.append((t, to, self.ready_at))
        return self.ready_at

    def effective(self, t: float) -> str:
        return self.target if t >= self.ready_at else "TRANSITION"

    def power_mw(self, t: float) -> float:
        m = self.effective(t)
        return {"GEN": self.mw, "PUMP": -self.mw}.get(m, 0.0)


def plan_pumping(surplus_forecast_mw: list[float], step_s: float, unit: HydroUnit, margin_s: float = 120.0, min_surplus_mw: float | None = None) -> list[tuple[float, str]]:
    """Command times so that the unit is PUMPING when the forecast surplus >= its rating and back to GEN before the surplus ends; returns [(t_command, mode)]."""
    thr = unit.mw if min_surplus_mw is None else min_surplus_mw
    d_pump = TRANSITIONS[unit.kind][("GEN", "PUMP")]; d_gen = TRANSITIONS[unit.kind][("PUMP", "GEN")]
    cmds = []; i = 0; n = len(surplus_forecast_mw)
    while i < n:
        if surplus_forecast_mw[i] >= thr:
            j = i
            while j < n and surplus_forecast_mw[j] >= thr:
                j += 1
            t_on = i * step_s - d_pump - margin_s; t_off = j * step_s - d_gen - margin_s
            if t_off > t_on + d_pump:                               # worth the wear: pumping lasts longer than the mode change
                cmds.append((max(t_on, 0.0), "PUMP")); cmds.append((t_off, "GEN"))
            i = j
        else:
            i += 1
    return cmds


@dataclass
class Sink:
    name: str
    mw: float
    ramp_mw_min: float
    eff: float = 1.0
    energy_headroom_mwh: float = float("inf")
    priority: int = 0                 # lower = used first
    absorbed: float = 0.0             # MW at the last step


class SurplusAllocator:
    def __init__(self, sinks: list[Sink]):
        self.sinks = sorted(sinks, key=lambda s: s.priority)

    def step(self, surplus_mw: float, dt_s: float) -> dict:
        left = surplus_mw; per = {}
        for s in self.sinks:
            lim = min(s.mw, s.absorbed + s.ramp_mw_min * dt_s / 60.0, s.energy_headroom_mwh * 3600.0 / dt_s / max(s.eff, 1e-9))
            take = max(min(left, lim), 0.0)
            ramp_down = max(s.absorbed - s.ramp_mw_min * dt_s / 60.0, 0.0)
            take = max(take, min(ramp_down, left)) if left > 0 else take
            s.absorbed = take; s.energy_headroom_mwh -= take * s.eff * dt_s / 3600.0 if s.energy_headroom_mwh != float("inf") else 0.0
            per[s.name] = take; left -= take
        return {"absorbed": per, "curtailed_mw": max(left, 0.0)}


def plan_around_baseload(baseload_mw: float, demand_mw: list[float], sinks: list[Sink], step_s: float, trip_at: int | None = None, export_lost_mw: float = 0.0) -> dict:
    """Surplus = baseload (+ other must-run) minus demand. A trip of the export line removes ``export_lost_mw`` of demand at once."""
    alloc = SurplusAllocator([Sink(**vars(s)) for s in sinks]); rows = []; worst = 0.0
    for i, d in enumerate(demand_mw):
        dem = d - (export_lost_mw if trip_at is not None and i >= trip_at else 0.0)
        r = alloc.step(max(baseload_mw - dem, 0.0), step_s)
        rows.append(r["curtailed_mw"]); worst = max(worst, r["curtailed_mw"])
    return {"curtailed_trace_mw": rows, "worst_unabsorbed_mw": worst, "command_to_reactor": None}

from gridos.l3_packets.market import FlexLoad, negative_price_dispatch  # noqa: E402,F401  (EU pack: defined in the market layer, re-exported here)
