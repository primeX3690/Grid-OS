"""Excitation + machine-protection scenarios on the SMIB model: PSS damping, UEL, loss-of-synchronism, V/Hz."""
from __future__ import annotations

import math

import numpy as np

from gridos.l1_twin.machine import SMIB, GovParams, MachineParams, PSSParams, SatParams, UELParams
from gridos.l4_ai.gen_protection import LossOfSyncRelay, VoltsPerHzRelay


def pss_damping(dt: float = 0.002, T: float = 12.0) -> dict:
    out = {}
    for tag, on in (("no_pss", False), ("pss", True)):
        m = SMIB(pss=PSSParams(enabled=on))
        mode = m.electromechanical_mode()
        w = []
        for i in range(int(T / dt)):
            if i == int(1 / dt):
                m.pm += 0.02
            m.step(dt); w.append(abs(m.x[1]))
        w = np.array(w)
        out[tag] = {"mode_hz": round(mode["freq_hz"], 2), "damping_ratio": round(mode["damping_ratio"], 3),
                    "peak_dw_1_3s": float(w[int(1 / dt):int(3 / dt)].max()), "peak_dw_last_3s": float(w[-int(3 / dt):].max())}
    return out


def uel_case(uel: bool, vstep: float = 1.12, xb: float = 0.8, p0: float = 0.8, T: float = 15.0, dt: float = 0.002) -> dict:
    """Weak network, system voltage rises by `vstep` at t = 1 s; the AVR cuts excitation to hold Vt and the machine absorbs Q."""
    m = SMIB(mp=MachineParams(p0=p0, q0=0.0, xb=xb), uel=UELParams(enabled=uel, q0=0.1, q1=0.0, ku=40.0))
    vhz, d_max, q, vt = VoltsPerHzRelay(), 0.0, [], []
    for i in range(int(T / dt)):
        if i == int(1 / dt):
            m.vinf *= vstep
        m.step(dt); o = m.outputs()
        d_max = max(d_max, m.x[0]); q.append(o["q_t"]); vt.append(o["vt_mag"])
        if m.t > 3.0:
            vhz.step(m.t, dt, o["vt_mag"])
    return {"uel": uel, "slipped": d_max > math.pi, "max_delta_deg": round(math.degrees(min(d_max, 99.0)), 0), "final_q_pu": round(q[-1], 3) if not d_max > math.pi else None,
            "final_vt_pu": round(vt[-1], 3) if not d_max > math.pi else None, "vhz_trip_s": vhz.tripped_at}


def fault_case(clear_s: float, pss: bool = True, line_trip: bool = True, T: float = 6.0, dt: float = 0.002) -> dict:
    m = SMIB(pss=PSSParams(enabled=pss)); r = LossOfSyncRelay()
    t_pi, dmax = None, 0.0
    for _ in range(int(T / dt)):
        t = m.t
        if abs(t - 0.5) < dt / 2:
            m.yf = 1e4                                      # bolted three-phase fault at the HV bus
        if abs(t - (0.5 + clear_s)) < dt / 2:
            m.yf = 0.0; m.xb_scale = m.mp.line_trip_factor if line_trip else 1.0
        m.step(dt); r.step(m.t, m.outputs()["z"])
        dmax = max(dmax, m.x[0])
        if t_pi is None and m.x[0] > math.pi:
            t_pi = m.t
    return {"clear_s": clear_s, "stable": t_pi is None, "t_delta_180_s": t_pi, "relay_trip_s": r.tripped_at,
            "fault_blocked": r.blocked_faults, "max_delta_deg": round(math.degrees(min(dmax, 99.0)), 0)}


def los_scan(clears=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4), **kw) -> list[dict]:
    return [fault_case(c, **kw) for c in clears]


def governor_damping_sweep(t1_values=(0.05, 0.10, 0.15, 0.25), reheater=((2.0, 7.0), (0.5, 0.5)), p0: float = 0.9) -> dict:
    """Electromechanical-mode damping of the SMIB vs governor servo lag T1 (0.05-0.25 s) and reheater (T2, T3). `none` = no governor.
    A fast governor adds positive damping torque through the droop term; a slow one (or a long reheater) shifts the phase and loses it."""
    base = SMIB(mp=MachineParams(p0=p0)).electromechanical_mode()
    out = {"none": {"damping_ratio": round(base["damping_ratio"], 4), "freq_hz": round(base["freq_hz"], 3)}}
    for t2, t3 in reheater:
        for t1 in t1_values:
            m = SMIB(mp=MachineParams(p0=p0), gov=GovParams(enabled=True, t1=t1, t2=t2, t3=t3)).electromechanical_mode()
            out[f"T1={t1:g}s,T2/T3={t2:g}/{t3:g}"] = {"damping_ratio": round(m["damping_ratio"], 4), "freq_hz": round(m["freq_hz"], 3)}
    return out


def saturation_case() -> dict:
    """Same terminal operating point with and without open-circuit saturation: saturation needs more field voltage and lowers the margin to the ceiling."""
    ns, sat = SMIB(), SMIB(sat=SatParams(enabled=True))
    return {"efd_no_sat": round(float(ns.x[4]), 4), "efd_sat": round(float(sat.x[4]), 4), "extra_field_pct": round(100 * float(sat.x[4] / ns.x[4] - 1), 1),
            "ceiling_margin_no_sat": round(ns.avr.efd_max - float(ns.x[4]), 3), "ceiling_margin_sat": round(sat.avr.efd_max - float(sat.x[4]), 3),
            "se_at_1.0": round(sat.sat.se(1.0), 3), "se_at_1.2": round(sat.sat.se(1.2), 3)}


def governor_load_step(gov: GovParams, step: float = 0.1, T: float = 40.0, dt: float = 0.005) -> dict:
    """Reference step with the governor in service: the turbine follows the valve with the reheater lag and the valve rate limit."""
    m = SMIB(gov=gov, pss=PSSParams(enabled=True))        # PSS on: the bare machine is (by design of this test case) weakly damped, we want the turbine response
    pm = []
    for i in range(int(T / dt)):
        if i == int(1 / dt):
            m.pm += step
        m.step(dt)
        pm.append(m.mech_power())
    pm = np.array(pm)
    t90 = next((i * dt - 1.0 for i in range(int(1 / dt), len(pm)) if pm[i] - pm[int(1 / dt) - 1] >= 0.9 * step), None)
    return {"pm_end": float(pm[-1]), "pm_peak": float(pm.max()), "t90_s": None if t90 is None else round(t90, 2)}
