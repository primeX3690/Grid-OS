"""AI / hyperscale data-centre demand response: cut grid draw for a requested window without touching critical load.

Resources, used in this order (cheapest in risk first) and each limited by what it physically is:
1. deferrable compute: batch/training jobs that can checkpoint and pause. Up to ``flex_frac`` of IT load, after a ``notice_s`` ramp (a job needs time to reach a checkpoint).
2. on-site battery: power ``bess_mw`` and energy ``bess_mwh`` (with ``bess_reserve_frac`` kept for ride-through of a real grid failure: a DR event must not eat the backup).
3. standby generators: only if the operator's emissions permit allows it (``genset_hours_left``), after ``genset_start_s``; with shorter notice the reduction starts late and the window average drops accordingly. Gensets are never used if the permit is exhausted: the shortfall is reported instead.
Critical IT load and cooling are never reduced; the facility's ``pue`` converts IT reduction into grid reduction (cooling follows IT).
``plan`` returns, per resource, MW delivered over the window, the energy used, the achieved grid reduction and the shortfall. It never promises more than the sum of what is feasible.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Facility:
    it_load_mw: float
    pue: float = 1.3
    flex_frac: float = 0.25              # deferrable fraction of IT load
    notice_s: float = 300.0              # ramp time for deferring jobs
    bess_mw: float = 20.0
    bess_mwh: float = 40.0
    bess_soc_frac: float = 0.9
    bess_reserve_frac: float = 0.3       # of capacity, kept for backup
    genset_mw: float = 60.0
    genset_start_s: float = 15.0
    genset_hours_left: float = 20.0      # permit hours left this year
    genset_allowed: bool = True

    @property
    def grid_mw(self) -> float:
        return self.it_load_mw * self.pue


def plan(f: Facility, request_mw: float, duration_h: float, notice_s: float = 600.0, use_gensets: bool = True) -> dict:
    left = request_mw
    out = {"request_mw": request_mw, "duration_h": duration_h}
    # 1 deferrable compute (needs notice to reach checkpoints; partial credit if notice is short)
    ramp = min(1.0, notice_s / f.notice_s) if f.notice_s > 0 else 1.0
    comp_it = f.it_load_mw * f.flex_frac * ramp
    comp_grid = comp_it * f.pue
    comp = min(left, comp_grid); left -= comp
    # 2 battery with reserve
    usable_mwh = max(0.0, f.bess_mwh * (f.bess_soc_frac - f.bess_reserve_frac))
    bess_mw = min(left, f.bess_mw, usable_mwh / duration_h) if duration_h > 0 else 0.0
    left -= bess_mw; bess_mwh = bess_mw * duration_h
    # 3 gensets: they start before they can take load, so with short notice the reduction is delayed (average over the window is lower), not bridged by the battery
    gen_mw = 0.0; gen_h = 0.0; delay_s = 0.0
    if use_gensets and f.genset_allowed and left > 1e-9 and f.genset_hours_left >= duration_h:
        gen_nom = min(left, f.genset_mw); delay_s = max(0.0, f.genset_start_s - notice_s)
        gen_mw = gen_nom * max(0.0, 1.0 - delay_s / (duration_h * 3600.0)); gen_h = duration_h
        left -= gen_mw
    out.update({"deferrable_compute_mw": comp, "battery_mw": bess_mw, "battery_mwh": bess_mwh, "genset_mw": gen_mw, "genset_delay_s": delay_s,
                "genset_hours_used": gen_h, "reduction_mw": request_mw - left, "shortfall_mw": max(left, 0.0),
                "grid_draw_after_mw": f.grid_mw - (request_mw - left), "critical_load_touched": False,
                "note": "gensets add local emissions and need the permit hours; the battery reserve is held back for real outages"})
    return out
