"""Layer 5 — regulatory / grid-code sandbox.

Codes below are ILLUSTRATIVE DEFAULTS compiled from public descriptions and
flagged `verified=False`. Before any regulatory claim, load the operator's
current published code into `GridCode` (the sandbox logic does not change).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from gridos.l4_ai.controllers import SIConfig


@dataclass(frozen=True)
class GridCode:
    code_id: str
    region: str
    f_nom: float
    normal_band_hz: tuple          # (low, high) absolute Hz — normal operation
    max_dev_hz: float              # steady-state alert/emergency deviation
    rocof_limit_hz_s: float
    ufls_first_stage_hz: float
    reference: str
    verified: bool = False


GRID_CODES = {
    "IN-IEGC": GridCode("IN-IEGC", "India", 50.0, (49.90, 50.05), 0.60, 1.0, 49.2,
                        "CERC Indian Electricity Grid Code (band 49.90-50.05 Hz)"),
    "EU-SOGL": GridCode("EU-SOGL", "Europe CE", 50.0, (49.95, 50.05), 0.20, 2.0, 49.0,
                        "ENTSO-E System Operation Guideline / RfG (standard range +-50 mHz)"),
    "ME-GCC": GridCode("ME-GCC", "Middle East GCC", 50.0, (49.80, 50.20), 0.50, 1.0, 48.8,
                       "GCC interconnection grid code (illustrative)"),
    "NP-NEA": GridCode("NP-NEA", "Nepal", 50.0, (49.50, 50.50), 1.00, 1.5, 48.8,
                       "Nepal Grid Code (illustrative)"),
    "SA-60HZ": GridCode("SA-60HZ", "Saudi Arabia", 60.0, (59.76, 60.24), 0.60, 1.0, 58.8,
                        "Saudi 60 Hz grid (illustrative)"),
}


@dataclass
class ComplianceReport:
    code_id: str
    pct_time_in_band: float
    max_deviation_hz: float
    max_rocof_hz_s: float
    violations: list
    compliant: bool


def evaluate(code: GridCode, f_trace: np.ndarray, dt: float, ignore_first_s: float = 0.0) -> ComplianceReport:
    f = np.asarray(f_trace)[int(ignore_first_s / dt):]
    lo, hi = code.normal_band_hz
    in_band = float(np.mean((f >= lo) & (f <= hi)) * 100)
    dev = float(np.max(np.abs(f - code.f_nom)))
    rocof = float(np.max(np.abs(np.diff(f)) / dt)) if len(f) > 1 else 0.0
    viol = []
    if dev > code.max_dev_hz:
        viol.append(f"max deviation {dev:.3f} Hz > {code.max_dev_hz} Hz")
    if rocof > code.rocof_limit_hz_s:
        viol.append(f"RoCoF {rocof:.2f} Hz/s > {code.rocof_limit_hz_s} Hz/s")
    return ComplianceReport(code.code_id, in_band, dev, rocof, viol, not viol)


def adapt_controller(code: GridCode, base: SIConfig | None = None) -> SIConfig:
    """Retune synthetic-inertia deadband/droop to the selected grid code."""
    base = base or SIConfig()
    half_band = (code.normal_band_hz[1] - code.normal_band_hz[0]) / 2
    return replace(base, deadband_hz=min(half_band * 0.3, 0.05),
                   droop_pu=0.04 if code.max_dev_hz <= 0.5 else 0.05)
