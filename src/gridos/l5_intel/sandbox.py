"""Layer 5 — Regulatory Sandbox Mode.

Switch an *already running* edge agent between national grid codes without a
restart: deadband/droop (synthetic inertia) and the UFLS ladder are retuned
from the selected `GridCode`, then compliance is scored on the resulting
frequency trace. Codes are illustrative (see compliance.py) — structure is what
matters; swap in verified tables per operator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.l1_twin.area import Area
from .compliance import GRID_CODES, GridCode, adapt_controller, evaluate


def ufls_stages_for(code: GridCode, f_nom: float, frac: float = 0.08) -> list:
    """UFLS ladder expressed in 50 Hz-equivalent thresholds (the controller re-offsets for 60 Hz grids)."""
    off = f_nom - 50.0
    first = code.ufls_first_stage_hz - off
    return [(first, frac), (first - 0.2, frac), (first - 0.4, frac)]


@dataclass
class RegulatorySandbox:
    area: Area
    agent: EdgeAgent
    active: GridCode | None = None
    history: list = field(default_factory=list)

    def apply(self, code_id: str) -> GridCode:
        code = GRID_CODES[code_id]
        if abs(code.f_nom - self.area.f_nom) > 1e-9:
            raise ValueError(f"{code_id} is a {code.f_nom} Hz code; area runs at {self.area.f_nom} Hz")
        self.agent.reconfigure(adapt_controller(code), ufls_stages_for(code, self.area.f_nom))
        self.active = code
        self.history.append((round(self.area.t, 2), code_id))
        return code


def _run(code_id: str, duration_s: float, dt: float, incident_mw: float) -> dict:
    from gridos.sim.scenarios import build_demo_area, _settle
    code = GRID_CODES[code_id]
    a = build_demo_area(f_nom=code.f_nom)
    a.generators[2].online = False; a.generators[2].p = 0.0
    a.generators[3].avail, a.generators[4].avail = 0.60, 0.55
    agent = EdgeAgent(a)
    sb = RegulatorySandbox(a, agent); sb.apply(code_id)
    _settle(a, agent, dt, 5.0)
    from gridos.common.types import Priority
    from gridos.l1_twin.components import LoadBlock
    a.loads.append(LoadBlock("incident", incident_mw, Priority.NORMAL))   # reference incident: sudden demand step
    a.t = 0.0
    f = []
    for _ in range(int(duration_s / dt)):
        agent.step(dt); a.step(dt); f.append(a.f)
    f = np.array(f)
    rep = evaluate(code, f, dt)
    return {"code": code_id, "f_nom": code.f_nom, "nadir_hz": round(float(f.min()), 3),
            "max_dev_hz": round(rep.max_deviation_hz, 3), "pct_in_band": round(rep.pct_time_in_band, 1),
            "max_rocof": round(rep.max_rocof_hz_s, 2), "ufls_events": len(agent.ufls_log),
            "compliant": rep.compliant, "violations": rep.violations, "verified_code": code.verified}


def compare_codes(code_ids=tuple(GRID_CODES), duration_s: float = 40.0, dt: float = 0.05,
                  incident_mw: float = 12.0) -> list[dict]:
    """Same disturbance, each country's code: the 'adapts to every grid code' proof."""
    return [_run(c, duration_s, dt, incident_mw) for c in code_ids]


def live_switch(first: str = "NP-NEA", second: str = "EU-SOGL", switch_at_s: float = 10.0,
                duration_s: float = 30.0, dt: float = 0.05) -> dict:
    """Run under one code and hot-switch to another mid-simulation (no restart, state preserved)."""
    from gridos.sim.scenarios import build_demo_area, _settle
    a = build_demo_area()
    agent = EdgeAgent(a); sb = RegulatorySandbox(a, agent); sb.apply(first)
    _settle(a, agent, dt, 3.0)
    a.t = 0.0; switched = False; f = []
    for _ in range(int(duration_s / dt)):
        if not switched and a.t >= switch_at_s:
            sb.apply(second); switched = True
        agent.step(dt); a.step(dt); f.append(a.f)
    return {"history": sb.history, "deadband_after_hz": agent.si_cfg.deadband_hz, "f_final": f[-1],
            "f_trace": np.array(f)}
