"""Operating constraints of the generation stages the design note lists (coal, gas, hydro, nuclear, solar, wind, biomass) and a placeholder for fusion.

TYPICAL published ranges, not a particular plant: a real unit's min stable load, ramp, start time and inertia come from its own test data. ``controllable``
says what GRID-OS may do: dispatch (schedule within limits), curtail (reduce only), or observe (it must not command it). Nuclear is ``observe``: reactor
control sits in safety-classified instrumentation and is out of scope; GRID-OS plans AROUND a baseload unit (where its surplus goes), it does not command it.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UnitType:
    name: str
    min_stable_frac: float        # of rated, when committed
    ramp_pct_per_min: float       # of rated, up or down
    start_hot_min: float
    start_cold_min: float
    inertia_h_s: float
    controllable: str             # dispatch | curtail | observe | n/a
    note: str = ""


GENERATION = {
    "coal": UnitType("coal", 0.55, 1.0, 120, 600, 4.5, "dispatch", "Indian norm 55 % min load; flexible-operation target 40 % and 3 %/min needs retrofit"),
    "gas_ccgt": UnitType("gas_ccgt", 0.45, 3.0, 60, 180, 4.0, "dispatch", "open-cycle peakers ramp faster, 10 %/min and above"),
    "hydro": UnitType("hydro", 0.0, 30.0, 2, 5, 3.0, "dispatch", "limited by head, rough zones and water release rules; pumped storage also needs the mode change in docs"),
    "nuclear": UnitType("nuclear", 0.9, 0.0, 1440, 4320, 4.0, "observe", "baseload; load-following is a plant licensing/policy decision, not a grid-software one"),
    "solar_pv": UnitType("solar_pv", 0.0, 100.0, 0, 0, 0.0, "curtail", "inverter-based: no inertia unless grid-forming; output set by irradiance"),
    "wind": UnitType("wind", 0.0, 100.0, 0, 0, 0.0, "curtail", "inverter-based; synthetic inertia is a control function, not physics"),
    "biomass": UnitType("biomass", 0.5, 2.0, 120, 480, 3.5, "dispatch", "steam cycle; fuel supply and seasonality dominate"),
    "fusion": UnitType("fusion", 0.0, 0.0, 0, 0, 0.0, "n/a", "no grid-connected fusion plant exists; listed so nothing here is read as a model of one"),
}
