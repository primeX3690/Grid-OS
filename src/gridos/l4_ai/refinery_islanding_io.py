"""Load a site description (generators, loads, import) from CSV so a real tie/load list can be run through ``refinery_islanding`` and ``refinery_dynamic`` without code changes.

gens.csv : name,p_mw,p_max_mw,h_s,droop,tau_g_s[,s_mva]
loads.csv: name,mw,priority          (priority 0 = critical, never shed; larger = shed first)
The import is not an input: it is the difference between load and generation, and the loader refuses a site where that is negative (export islanding is a different problem).
"""
from __future__ import annotations

import csv

from .refinery_islanding import Gen, Island, Load


def load_site(gens_csv: str, loads_csv: str, trip_hz: float = 47.5) -> Island:
    gens, loads = [], []
    with open(gens_csv, newline="", encoding="utf-8") as fh:
        for i, r in enumerate(csv.DictReader(fh), start=2):
            try:
                gens.append(Gen(r["name"], float(r["p_mw"]), float(r["p_max_mw"]), float(r["h_s"]), float(r["droop"]), float(r["tau_g_s"]), float(r["s_mva"]) if r.get("s_mva") else None))
            except (KeyError, ValueError) as e:
                raise ValueError(f"{gens_csv} line {i}: {e}")
    with open(loads_csv, newline="", encoding="utf-8") as fh:
        for i, r in enumerate(csv.DictReader(fh), start=2):
            try:
                loads.append(Load(r["name"], float(r["mw"]), int(r["priority"])))
            except (KeyError, ValueError) as e:
                raise ValueError(f"{loads_csv} line {i}: {e}")
    if not gens or not loads:
        raise ValueError("empty site")
    imp = sum(l.mw for l in loads) - sum(g.p_mw for g in gens)
    if imp < 0:
        raise ValueError(f"site exports {-imp:.1f} MW: this module covers import loss only")
    for g in gens:
        if g.p_mw > g.p_max_mw:
            raise ValueError(f"{g.name}: p_mw above p_max_mw")
    return Island(gens, loads, p_import_mw=imp, trip_hz=trip_hz)
