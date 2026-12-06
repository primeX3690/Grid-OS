"""Real-data entry points: demand CSV loader and grid-code JSON loader.

Drop an operator's published numbers in here; nothing else in the stack changes.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .compliance import GRID_CODES, GridCode


def load_demand_csv(path: str, load_col: str = "load_mw", temp_col: str | None = "temp_c",
                    time_col: str | None = None, hourly: bool = True):
    """Return (hours, temp_c, load_mw). Rows must be hourly-ordered; missing temperature -> NaN-filled by mean.
    Missing/NaN load values are linearly interpolated (and counted in the returned `quality` dict)."""
    rows = list(csv.DictReader(open(path, newline="")))
    if not rows:
        raise ValueError("empty csv")
    load = np.array([float(r[load_col]) if r.get(load_col, "") not in ("", "nan", "NaN") else np.nan for r in rows])
    temp = np.array([float(r[temp_col]) if temp_col and r.get(temp_col, "") not in ("", "nan", "NaN") else np.nan for r in rows])
    n_bad = int(np.isnan(load).sum())
    idx = np.arange(len(load))
    if n_bad:
        good = ~np.isnan(load)
        load = np.interp(idx, idx[good], load[good])
    if np.isnan(temp).all():
        temp = np.full(len(load), 20.0)
    elif np.isnan(temp).any():
        temp = np.where(np.isnan(temp), np.nanmean(temp), temp)
    return idx, temp, load, {"rows": len(load), "interpolated_load_values": n_bad}


def load_grid_code(path: str, register: bool = True) -> GridCode:
    """JSON keys: code_id, region, f_nom, normal_band_hz [lo, hi], max_dev_hz, rocof_limit_hz_s,
    ufls_first_stage_hz, reference, verified (set true only after checking against the published code)."""
    d = json.loads(Path(path).read_text())
    code = GridCode(d["code_id"], d["region"], float(d["f_nom"]), tuple(d["normal_band_hz"]), float(d["max_dev_hz"]),
                    float(d["rocof_limit_hz_s"]), float(d["ufls_first_stage_hz"]), d["reference"], bool(d.get("verified", False)))
    if register:
        GRID_CODES[code.code_id] = code
    return code
