"""Load a user-supplied aggregate grid spec (JSON) and turn it into a solvable bus-level network.

The spec defines areas (bus lists), inter-area lines (r, x pu, thermal limit MVA), the exchange step and default
protection settings. It does NOT define generation, intra-area wiring or reactive data, so those come from an explicit,
editable assumptions file (src/gridos/data/grid_assumptions.json): each area is wired as a low-impedance star around
its hub bus, generation sits at hub buses, loads follow the power factor and priority shares given there.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np

from gridos.common.types import Priority
from .powerflow import Network


def _data(name: str) -> Path:
    return Path(str(resources.files("gridos") / "data" / name))


@dataclass
class GridSpec:
    base_mva: float
    exchange_step_s: float
    areas: list
    lines: list
    trip_pu: float
    trip_delay_s: float
    raw: dict = field(repr=False, default_factory=dict)


def load_grid_spec(path: str | Path | None = None) -> GridSpec:
    d = json.loads(Path(path or _data("user_grid_spec.json")).read_text())
    for key in ("system_base_mva", "exchange_step_seconds", "aggregate_areas", "transmission_lines", "cascade_protection_defaults"):
        if key not in d:
            raise ValueError(f"grid spec missing '{key}'")
    buses = [b for a in d["aggregate_areas"] for b in a["buses"]]
    if len(buses) != len(set(buses)):
        raise ValueError("a bus appears in more than one area")
    ids = [l["line_id"] for l in d["transmission_lines"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate line_id")
    for l in d["transmission_lines"]:
        if l["from_bus"] not in buses or l["to_bus"] not in buses:
            raise ValueError(f"line {l['line_id']} references an unknown bus")
    p = d["cascade_protection_defaults"]
    return GridSpec(float(d["system_base_mva"]), float(d["exchange_step_seconds"]), d["aggregate_areas"],
                    d["transmission_lines"], float(p["overcurrent_threshold_pu"]), float(p["breaker_trip_delay_seconds"]), d)


def load_assumptions(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or _data("grid_assumptions.json")).read_text())


def load_timeline(path: str | Path | None = None) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path or _data("user_timeline.csv"), newline="")):
        rows.append({"t": float(r["timestamp"]), "loads": [float(r["area_1_load_mw"]), float(r["area_2_load_mw"]), float(r["area_3_load_mw"])],
                     "f": float(r["grid_frequency_hz"]), "status": r["status"]})
    return rows


@dataclass
class UserGrid:
    net: Network
    zones: list
    names: list
    priority_by_bus: dict
    line_rows: dict            # line_id -> branch row
    area_ids: list


def build_user_network(spec: GridSpec, ass: dict, loads_mw: dict, derate: float | None = None) -> UserGrid:
    derate = ass.get("stress_derate", 1.0) if derate is None else derate
    all_buses = sorted(b for a in spec.areas for b in a["buses"])
    idx = {b: i for i, b in enumerate(all_buses)}
    n = len(all_buses)
    tanphi = float(np.tan(np.arccos(ass.get("power_factor", 0.95))))
    shares = ass["load_priority_shares"]
    bus = np.zeros((n, 13)); gen = []
    zones, names, prio = [], [], {}
    area_of = {}
    for ai, a in enumerate(spec.areas):
        zones.append([idx[b] for b in a["buses"]]); names.append(a["name"])
        hub = a["buses"][0]
        for j, b in enumerate(a["buses"]):
            area_of[b] = ai
            sh = shares[j] if j < len(shares) else ["NORMAL", 1.0 / len(a["buses"])]
            pd = loads_mw[a["area_id"]] * sh[1]
            prio[b] = Priority[sh[0]]
            is_slack = b == hub and a["area_id"] == ass.get("slack_area", 2)
            has_gen = b == hub and str(a["area_id"]) in ass["generation_mw"]
            bus[idx[b]] = [b, 3 if is_slack else (2 if has_gen else 1), pd, pd * tanphi, 0, 0, a["area_id"], 1.0, 0.0, 230.0, 1, 1.1, 0.9]
            if has_gen:
                pg = ass["generation_mw"][str(a["area_id"])]
                pmax = 1.6 * pg
                gen.append([b, pg, 0.0, 0.6 * pmax, -0.4 * pmax, 1.01, spec.base_mva, 1, pmax, 0.0])
    br, rows = [], {}
    tie = ass["intra_area_tie"]
    for a in spec.areas:
        hub = a["buses"][0]
        for b in a["buses"][1:]:
            br.append([hub, b, tie["r_pu"], tie["x_pu"], 0.0, tie["rating_mva"], 0, 0, 0.0, 0.0, 1, -360, 360])
    for l in spec.lines:
        rows[l["line_id"]] = len(br)
        br.append([l["from_bus"], l["to_bus"], l["r_pu"], l["x_pu"], 0.0, l["thermal_limit_mva"] * derate, 0, 0, 0.0, 0.0, 1, -360, 360])
    net = Network("user-grid", spec.base_mva, bus, np.array(gen, float), np.array(br, float))
    return UserGrid(net, zones, names, prio, rows, [a["area_id"] for a in spec.areas])
