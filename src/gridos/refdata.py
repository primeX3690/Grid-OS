"""Loader for the reference data in data/reference/*.json: every file carries its sources and an as-of date, so a number used in a model can be traced to where it came from."""
from __future__ import annotations

import json
from pathlib import Path

_DIR = Path(__file__).resolve().parents[2] / "data" / "reference"


def load(name: str) -> dict:
    p = _DIR / f"{name}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    if "sources" not in d and "anchors" not in d and "practice" not in d:
        raise ValueError(f"{name}: reference file without sources")
    return d


def h2_value_inr_per_kg(scenario: str, netback_frac: float) -> float:
    """Hydrogen value for curtailment_opt: a sourced INR contract price times the project's own net-back fraction (no default: the net-back is a project fact)."""
    if not 0.0 < netback_frac <= 1.0:
        raise ValueError("netback_frac must be in (0, 1]")
    d = load("in_h2_prices")
    price = {"refinery_lowest": d["refinery_mode_2B"]["lowest_discovered"], "refinery_bpcl_hpcl": d["refinery_mode_2B"]["bpcl_hpcl_discovered"]}
    if scenario not in price:
        raise ValueError(f"scenario must be one of {sorted(price)}")
    return price[scenario] * netback_frac
