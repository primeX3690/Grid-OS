"""Intentional islanding of a sub-zone and its survival (design note, Act 5: a sub-zone detaches from the stressed main grid and runs on its own).

Island = grid-forming battery + local generation + loads. At the instant the tie opens the island loses whatever it was importing; the frequency then follows
2H df/dt = P_gen + P_bess - P_load (per unit, H small because the island is mostly converters, partly virtual inertia) with the battery's droop and limits and an
under-frequency load-shedding ladder. Two modes are compared: ``planned`` (the battery is pre-loaded to take over the import over a few seconds BEFORE the tie opens, so the open is
seamless) and ``unplanned`` (the tie opens on a fault with the import still flowing). Detection (voltage/frequency/ROCOF thresholds) is a timer here; the static switch is hardware
(about a cycle). Results are for the modelled zone only.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

from dataclasses import dataclass


@dataclass
class Zone:
    load_mw: float = 40.0
    local_gen_mw: float = 22.0          # PV + small gen at the moment of islanding
    bess_mw: float = 20.0
    bess_mwh: float = 12.0
    bess_soc: float = 0.7
    h_s: float = 1.2                    # island inertia constant (virtual + rotating), seconds on the island base
    droop: float = 0.04                 # 4 % droop of the battery
    load_damping: float = 1.0           # pu load change per pu frequency change
    f_nom: float = _dc_field(default_factory=nominal_frequency)
    ufls: tuple = ((49.2, 0.08), (48.8, 0.10), (48.4, 0.12))      # (threshold Hz, fraction of load shed), 0.2 s delay
    ufls_delay_s: float = 0.2

    @property
    def import_mw(self) -> float:
        return self.load_mw - self.local_gen_mw


def simulate(z: Zone, mode: str = "planned", t_end: float = 30.0, dt: float = 0.005, preload_s: float = 6.0, use_bess: bool = True, use_ufls: bool = True) -> dict:
    f = z.f_nom; load = z.load_mw; base = z.load_mw; soc = z.bess_soc * z.bess_mwh
    imp0 = z.import_mw; t_open = preload_s if mode == "planned" else 1.0
    shed = [False] * len(z.ufls); pend = [None] * len(z.ufls); shed_mw = 0.0
    trace = []; f_min = z.f_nom; bess_p = 0.0
    n = int(t_end / dt)
    for i in range(n):
        t = i * dt
        islanded = t >= t_open
        # battery set-point: planned mode ramps the battery up to the import BEFORE the open (the tie import falls to zero as the battery takes over)
        droop_p = (z.f_nom - f) / z.f_nom / z.droop * z.bess_mw if use_bess else 0.0
        if use_bess and mode == "planned" and not islanded:
            target = imp0 * min(t / (t_open - 0.5), 1.0) if t_open > 0.5 else imp0
        else:
            target = droop_p if islanded else 0.0
        if islanded and use_bess and mode == "planned":
            target = imp0 + droop_p                                    # holds the pre-opening operating point plus droop
        bess_p = max(min(target, z.bess_mw), -z.bess_mw)
        if soc <= 0.0 and bess_p > 0:
            bess_p = 0.0
        if islanded:
            p_load = load * (1 + z.load_damping * (f - z.f_nom) / z.f_nom)
            tie = 0.0
        else:
            p_load = load; tie = max(z.load_mw - z.local_gen_mw - bess_p, 0.0)          # the main grid still covers the rest and holds the frequency
        if islanded:
            dp = (z.local_gen_mw + bess_p - p_load) / base
            f += dt * z.f_nom * dp / (2 * z.h_s)
            soc = max(soc - max(bess_p, 0.0) * dt / 3600.0, 0.0)
        else:
            f = z.f_nom
        if use_ufls and islanded:
            for k, (thr, frac) in enumerate(z.ufls):
                if not shed[k] and f < thr:
                    if pend[k] is None:
                        pend[k] = t + z.ufls_delay_s
                    elif t >= pend[k]:
                        shed[k] = True; amt = frac * base; load -= amt; shed_mw += amt
                elif not shed[k]:
                    pend[k] = None
        f_min = min(f_min, f)
        if i % int(0.05 / dt) == 0:
            trace.append((t, f, bess_p, load, tie))
    survived = f > 47.5 and f_min > 47.5
    return {"mode": mode, "survived": survived, "f_min_hz": f_min, "f_end_hz": f, "shed_mw": shed_mw, "import_lost_mw": imp0, "bess_soc_end": soc / z.bess_mwh, "trace": trace}
