"""Area-level grid spec (capacities + line limits in MW + derating assumption) and its demand/generation/risk timeline.

Derating semantics are taken from the numbers in the file, not from the label: `derating_factor_assumption: 0.30` with
800 -> 560 MW and 400 -> 280 MW means a 30 % REDUCTION (multiplier 0.70). `check_derating()` verifies every derated figure.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .gridspec import _data


@dataclass
class AreaSpec:
    base_mva: float
    exchange_step_s: float
    derating: float
    areas: list
    lines: list
    raw: dict = field(repr=False, default_factory=dict)

    @property
    def multiplier(self) -> float:
        return 1.0 - self.derating

    @property
    def total_capacity_mw(self) -> float:
        return sum(a["total_generation_capacity_mw"] for a in self.areas)

    @property
    def derated_capacity_mw(self) -> float:
        return sum(a["derated_max_capacity_mw"] for a in self.areas)


def load_area_spec(path: str | Path | None = None) -> AreaSpec:
    d = json.loads(Path(path or _data("area_grid_spec.json")).read_text())
    for k in ("system_base_mva", "exchange_step_seconds", "derating_factor_assumption", "aggregate_areas", "transmission_lines"):
        if k not in d:
            raise ValueError(f"area spec missing '{k}'")
    ids = [a["area_id"] for a in d["aggregate_areas"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate area_id")
    for l in d["transmission_lines"]:
        if l["from_area"] not in ids or l["to_area"] not in ids:
            raise ValueError(f"line {l['line_id']} references an unknown area")
        if l["derated_trip_limit_mw"] > l["normal_limit_mw"]:
            raise ValueError(f"line {l['line_id']}: derated limit above normal limit")
    for a in d["aggregate_areas"]:
        if a["derated_max_capacity_mw"] > a["total_generation_capacity_mw"]:
            raise ValueError(f"area {a['name']}: derated capacity above total capacity")
    return AreaSpec(float(d["system_base_mva"]), float(d["exchange_step_seconds"]), float(d["derating_factor_assumption"]),
                    d["aggregate_areas"], d["transmission_lines"], d)


def check_derating(spec: AreaSpec, tol: float = 1e-6) -> dict:
    """Every derated number vs normal x (1 - factor). Returns the implied multiplier and any mismatches."""
    bad, implied = [], []
    for a in spec.areas:
        implied.append(a["derated_max_capacity_mw"] / a["total_generation_capacity_mw"])
        if abs(implied[-1] - spec.multiplier) > 1e-3:
            bad.append(a["name"])
    for l in spec.lines:
        implied.append(l["derated_trip_limit_mw"] / l["normal_limit_mw"])
        if abs(implied[-1] - spec.multiplier) > 1e-3:
            bad.append(l["line_id"])
    return {"declared_factor": spec.derating, "implied_multiplier": round(float(np.mean(implied)), 4),
            "consistent": not bad, "mismatches": bad,
            "meaning": f"limits and capacities are reduced by {spec.derating:.0%} (x{spec.multiplier:.2f}), not multiplied by {spec.derating:.2f}"}


def load_area_timeline(path: str | Path | None = None) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path or _data("area_timeline.csv"), newline="")):
        rows.append({"t": float(r["timestamp"]), "demand": [float(r[f"area_{i}_demand_mw"]) for i in (1, 2, 3)],
                     "gen": float(r["total_generation_mw"]), "risk": float(r["cascade_risk_score"])})
    return rows


def load_assumptions_v2(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or _data("grid_assumptions_v2.json")).read_text())


# ---- cascade risk score ----------------------------------------------------------------------------------------
def logistic_risk(u: float, k: float, u0: float) -> float:
    return float(1.0 / (1.0 + np.exp(-k * (u - u0))))


def fit_risk_model(spec: AreaSpec, rows: list[dict]) -> dict:
    """Calibrate risk = logistic(k * (utilisation - u0)) on the user's own score column. Utilisation = total demand /
    derated capacity. 7 points, 2 parameters: this is a calibration, NOT a validation."""
    u = np.array([sum(r["demand"]) / spec.derated_capacity_mw for r in rows])
    y = np.array([r["risk"] for r in rows])
    best = (1e9, 0, 0)
    for k in np.linspace(10, 60, 101):
        for u0 in np.linspace(0.78, 0.95, 171):
            err = float(np.mean((1 / (1 + np.exp(-k * (u - u0))) - y) ** 2))
            if err < best[0]:
                best = (err, float(k), float(u0))
    pred = 1 / (1 + np.exp(-best[1] * (u - best[2])))
    return {"k": round(best[1], 2), "u0": round(best[2], 4), "mae": round(float(np.mean(np.abs(pred - y))), 3),
            "corr": round(float(np.corrcoef(pred, y)[0, 1]), 3), "pred": [round(float(p), 3) for p in pred],
            "utilisation": [round(float(x), 3) for x in u],
            "worst_miss": {"t": rows[int(np.argmax(np.abs(pred - y)))]["t"], "abs_err": round(float(np.max(np.abs(pred - y))), 3)}}


def adequacy_report(spec: AreaSpec | None = None, rows: list[dict] | None = None, ass: dict | None = None) -> dict:
    """What the data itself says: utilisation, reserve, N-1 security and line loading (proportional dispatch)."""
    spec, rows, ass = spec or load_area_spec(), rows or load_area_timeline(), ass or load_assumptions_v2()
    cap = np.array([a["derated_max_capacity_mw"] for a in spec.areas], float)
    unit = ass["unit_size_mw_nameplate"] * spec.multiplier
    lim = {l["line_id"]: l["derated_trip_limit_mw"] for l in spec.lines}
    out = []
    for r in rows:
        d = np.array(r["demand"]); g = r["gen"] * cap / cap.sum()
        ex = g - d                                         # net export per area (chain 1-2-3 is radial: flows are exact)
        f12, f23 = ex[0], -ex[2]                           # MW from area 1 to 2, area 2 to 3
        out.append({"t": r["t"], "demand": d.sum(), "reserve_mw": spec.derated_capacity_mw - d.sum(),
                    "n_minus_1_secure": spec.derated_capacity_mw - d.sum() >= unit,
                    "area_util": [round(float(x), 3) for x in d / cap], "L1-2_pct": round(abs(f12) / lim["L1-2"] * 100, 1),
                    "L2-3_pct": round(abs(f23) / lim["L2-3"] * 100, 1), "risk_ref": r["risk"]})
    return {"derating": check_derating(spec), "largest_unit_derated_mw": unit, "rows": out,
            "max_line_pct": max(max(o["L1-2_pct"], o["L2-3_pct"]) for o in out),
            "insecure_at": [o["t"] for o in out if not o["n_minus_1_secure"]],
            "risk_model": fit_risk_model(spec, rows)}
