"""DLMS/COSEM tamper-event parsing. Event-log entries (IC 7 profile-generic: [time, event_code, ...]) are classified by a code table.

The default table is ILLUSTRATIVE and MUST be checked against the meter vendor's event list / the utility's IS 15959-2 (or local)
specification before use - code numbers differ between meter families. Load a utility table with ``load_code_table(path)`` (JSON/YAML
mapping str(code) -> {"category":..., "occurrence": true|false, "weight":...}) so no source change is needed per vendor.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

CATEGORIES = ("cover_open", "magnetic", "neutral_disturbance", "phase_reversal", "current_bypass", "voltage_missing", "other")

DEFAULT_CODE_TABLE = {
    201: {"category": "cover_open", "occurrence": True, "weight": 0.9}, 202: {"category": "cover_open", "occurrence": False, "weight": 0.0},
    203: {"category": "magnetic", "occurrence": True, "weight": 1.0}, 204: {"category": "magnetic", "occurrence": False, "weight": 0.0},
    205: {"category": "neutral_disturbance", "occurrence": True, "weight": 0.9}, 206: {"category": "neutral_disturbance", "occurrence": False, "weight": 0.0},
    207: {"category": "phase_reversal", "occurrence": True, "weight": 0.7}, 208: {"category": "phase_reversal", "occurrence": False, "weight": 0.0},
    209: {"category": "current_bypass", "occurrence": True, "weight": 1.0}, 210: {"category": "current_bypass", "occurrence": False, "weight": 0.0},
    1: {"category": "voltage_missing", "occurrence": True, "weight": 0.3}, 2: {"category": "voltage_missing", "occurrence": False, "weight": 0.0},
}


def load_code_table(path: str) -> dict:
    if path.endswith((".yaml", ".yml")):
        import yaml
        raw = yaml.safe_load(open(path))
    else:
        raw = json.load(open(path))
    return {int(k): v for k, v in raw.items()}


@dataclass(frozen=True)
class TamperEvent:
    meter: str
    t: float
    category: str
    occurrence: bool
    weight: float
    code: int


def parse_event_log(meter: str, entries, table: dict | None = None) -> list[TamperEvent]:
    """``entries``: iterable of (timestamp_s, event_code) or A-XDR-decoded rows [time, code, ...] (see native_bridge.dlms_decode_data)."""
    table = table or DEFAULT_CODE_TABLE
    out = []
    for e in entries:
        t, code = float(e[0]), int(e[1])
        d = table.get(code)
        if d is None:
            out.append(TamperEvent(meter, t, "other", True, 0.0, code))
        else:
            out.append(TamperEvent(meter, t, d["category"], bool(d["occurrence"]), float(d.get("weight", 0.0)), code))
    return sorted(out, key=lambda x: x.t)


def tamper_score(events: list[TamperEvent], now: float, half_life_s: float = 30 * 86400.0) -> dict:
    """Recency-weighted score from occurrence events (restorations score zero but do not erase history); per-category counts."""
    score, counts = 0.0, {}
    for e in events:
        if e.occurrence and e.weight > 0:
            score += e.weight * 0.5 ** (max(now - e.t, 0.0) / half_life_s)
            counts[e.category] = counts.get(e.category, 0) + 1
    return {"score": score, "counts": counts}
