"""Layer 4 - multi-machine dynamic model of a captive power plant island (classical machines on a Kron-reduced network), plus ROCOF-based shedding and a contingency table.

Upgrade over ``refinery_islanding`` (single machine equivalent): every generator has its own rotor angle and speed, its own governor, and the electrical power each machine delivers comes
from the network, so inter-machine swings, load sharing by network impedance and loss of synchronism appear.
Model: classical generators behind (x'd + step-up) with the plant bus voltage held at 1 pu by the AVRs (reactive power and voltage are NOT modelled), constant-POWER loads, tie to an
infinite bus through x_tie. With |V| fixed, P_i = b_i sin(delta_i - theta) with b_i = E/X_i and the bus angle theta follows in closed form from the power balance
sum_i b_i sin(delta_i - theta) [+ b_t sin(-theta) while the tie is closed] = P_load, i.e. C sin(phi - theta) = P_load with C e^{j phi} = sum b_i e^{j delta_i} (+ b_t). If |P_load| > C there is
no equilibrium: the island has lost synchronism / collapsed (reported as ``collapse``).
Pre-event state in closed form: theta = -asin(P_import / b_t), delta_i = theta + asin(Pm_i / b_i). Event: tie opens; shedding lowers P_load; RK4 on rotor angles and speeds,
governors (droop + first-order lag + headroom limit) per machine.
Schemes: ``none``, ``fast`` (pre-computed MW on the breaker signal, as in the single-machine module), ``rocof`` (deficit ESTIMATED from the measured COI rate of change of frequency in a
100 ms window, then one shed: deficit = -2 H S df/dt / f0, the principle of ROCOF-supervised schemes), plus frequency stages as backup in both.
What it still does not model: voltage dynamics and AVR/exciter (E' constant, V=1 for loads), turbine thermal limits, motor re-acceleration, protection of individual machines other than the
under-frequency trip, and the subtransient/saturation effects: results are an engineering screening, and a utility/EPC study with the site's machine data replaces them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .refinery_islanding import Island, Load, Stage, fast_shed_amount, pick, ufls_stages


@dataclass
class Net:
    xd_pu: float = 0.25            # transient reactance on own rating
    xstep_pu: float = 0.10         # step-up/unit reactance on own rating
    x_tie_pu: float = 0.06         # tie to the utility on the island base
    e_mag: float = 1.15            # internal EMF seen behind the reactance with V = 1 held by the AVR
    damping: float = 1.5           # load + machine damping, pu power per pu speed on island base


def _b(isl: Island, net: Net) -> np.ndarray:
    sb = isl.s_base
    return np.array([net.e_mag / ((net.xd_pu + net.xstep_pu) * sb / (g.s_mva or g.p_max_mw)) for g in isl.gens])


def _theta(b: np.ndarray, delta: np.ndarray, bt: float, p_load: float, tie: bool) -> float | None:
    z = np.sum(b * np.exp(1j * delta)) + (bt if tie else 0.0)
    C = abs(z)
    if abs(p_load) > C:
        return None
    return float(np.angle(z) - np.arcsin(p_load / C))


def initial_state(isl: Island, net: Net | None = None) -> dict:
    net = net or Net()
    sb = isl.s_base; b = _b(isl, net); bt = 1.0 / net.x_tie_pu
    pm = np.array([g.p_mw for g in isl.gens]) / sb
    imp = isl.p_import_mw / sb
    if abs(imp) >= bt or np.any(pm >= b):
        raise ValueError("operating point beyond the static transfer limit of the network model")
    theta = -np.arcsin(imp / bt)
    delta = theta + np.arcsin(pm / b)
    return {"delta": delta, "theta": theta, "pm_pu": pm, "p_load_pu": float(pm.sum() + imp), "import_mw": isl.p_import_mw}


def simulate(isl: Island, scheme: str = "fast", net: Net | None = None, t_end: float = 15.0, dt: float = 0.002, tie_open_t: float = 0.1, breaker_s: float = 0.080, relay_s: float = 0.020,
             stages: list[Stage] | None = None, fast_mw: float | None = None) -> dict:
    if scheme not in ("none", "fast", "rocof"):
        raise ValueError(scheme)
    net = net or Net()
    isl.check()
    n = len(isl.gens); sb = isl.s_base; f0 = isl.f_nom; w0 = 2 * np.pi * f0
    init = initial_state(isl, net); b = _b(isl, net); bt = 1.0 / net.x_tie_pu
    delta = init["delta"].copy(); dw = np.zeros(n); pm = init["pm_pu"].copy(); pset = pm.copy()
    H = np.array([g.h_s * (g.s_mva or g.p_max_mw) / sb for g in isl.gens]); Hsum = H.sum()
    R = np.array([g.droop * sb / (g.s_mva or g.p_max_mw) for g in isl.gens]); tau = np.array([g.tau_g_s for g in isl.gens]); pmax = np.array([g.p_max_mw for g in isl.gens]) / sb
    pl0 = init["p_load_pu"]; shed_pu = 0.0
    stg = [] if scheme == "none" else (stages if stages is not None else ufls_stages(isl)); armed = [True] * len(stg); below: list[float | None] = [None] * len(stg)
    tie = True; pending: list[tuple[float, float, str]] = []; shed_loads: list[Load] = []; events: list[tuple[float, str, float]] = []
    trip_t = None; collapse_t = None; critical = False; rocof_done = False; est_mw = None
    nsteps = int(t_end / dt); tr = np.empty((nsteps, 2 + n))

    def deriv(d, w, p, p_load, tie_):
        th = _theta(b, d, bt, p_load, tie_)
        if th is None:
            return None
        pe = b * np.sin(d - th)
        damp = net.damping * p_load / n
        return w0 * w, (p - pe - damp * w) / (2 * H)

    for k in range(nsteps):
        t = k * dt
        if tie and t >= tie_open_t:
            tie = False; events.append((t, "TIE_OPEN", isl.p_import_mw))
            if scheme == "fast":
                need = fast_shed_amount(isl) if fast_mw is None else fast_mw
                ch, got = pick(isl.loads, need)
                critical = got < need - 1e-9 and need > 0
                if ch:
                    shed_loads += ch; pending.append((t + relay_s + breaker_s, got, "FAST_SHED"))
        fcoi = f0 * (1 + float(np.sum(H * dw) / Hsum)); tr[k, 0] = t; tr[k, 1] = fcoi; tr[k, 2:] = f0 * (1 + dw)
        if scheme == "rocof" and not tie and not rocof_done and t >= tie_open_t + 0.15:
            i0 = int((tie_open_t + 0.05) / dt)
            slope = (tr[k, 1] - tr[i0, 1]) / ((k - i0) * dt)                 # Hz/s over the window
            est_mw = max(0.0, -2.0 * Hsum * sb * slope / f0); rocof_done = True      # deficit at the instant of separation
            est = fast_shed_amount(Island(isl.gens, isl.loads, p_import_mw=est_mw, f_nom=isl.f_nom, load_damping=isl.load_damping, trip_hz=isl.trip_hz))   # minus what the governors will deliver, plus margin
            ch, got = pick([l for l in isl.loads if l not in shed_loads], est)
            critical = critical or (got < est - 1e-9 and est > 0)
            if ch:
                shed_loads += ch; pending.append((t + relay_s + breaker_s, got, "ROCOF_SHED"))
        for i, st in enumerate(stg):
            if armed[i] and not tie and fcoi < st.f_hz:
                below[i] = t if below[i] is None else below[i]
                if t - below[i] >= st.delay_s:
                    armed[i] = False
                    ch, got = pick([l for l in isl.loads if l not in shed_loads], st.mw)
                    if ch:
                        shed_loads += ch; pending.append((t + relay_s + breaker_s, got, f"UFLS{i+1}"))
            elif armed[i]:
                below[i] = None
        for j in range(len(pending) - 1, -1, -1):
            if t >= pending[j][0]:
                shed_pu += pending[j][1] / sb; events.append((t, pending[j][2], pending[j][1])); pending.pop(j)
        p_load = pl0 - shed_pu
        tgt = np.clip(pset - dw / R, 0.0, pmax)
        k1 = deriv(delta, dw, pm, p_load, tie)
        if k1 is None:
            collapse_t = t; events.append((t, "LOSS_OF_SYNCHRONISM", 0.0)); nsteps = k + 1; break
        k2 = deriv(delta + 0.5 * dt * k1[0], dw + 0.5 * dt * k1[1], pm, p_load, tie)
        k3 = deriv(delta + 0.5 * dt * k2[0], dw + 0.5 * dt * k2[1], pm, p_load, tie) if k2 else None
        k4 = deriv(delta + dt * k3[0], dw + dt * k3[1], pm, p_load, tie) if k3 else None
        if k2 is None or k3 is None or k4 is None:
            collapse_t = t; events.append((t, "LOSS_OF_SYNCHRONISM", 0.0)); nsteps = k + 1; break
        delta = delta + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); dw = dw + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        pm = pm + (tgt - pm) * dt / tau
        if np.any(f0 * (1 + dw) < isl.trip_hz):
            trip_t = t; events.append((t, "GEN_UNDERFREQ_TRIP", 0.0)); nsteps = k + 1; break
    tr = tr[:nsteps]; fc = tr[:, 1]
    spread = float(np.degrees(np.max(np.abs(delta[:, None] - delta[None, :])))) if n > 1 else 0.0
    return {"scheme": scheme, "blackout": trip_t is not None or collapse_t is not None, "trip_time_s": trip_t, "collapse_time_s": collapse_t, "nadir_hz": float(fc.min()), "final_hz": float(fc[-1]),
            "machine_nadir_hz": [float(tr[:, 2 + i].min()) for i in range(n)], "shed_mw": float(sum(l.mw for l in shed_loads)), "shed_loads": [l.name for l in shed_loads],
            "critical_shed_needed": bool(critical), "rocof_estimated_deficit_mw": est_mw, "final_angle_spread_deg": spread, "events": events,
            "import_mw_pre_event": init["import_mw"], "trace": tr}


def contingency_table(isl: Island, import_levels_mw: list[float], ride_s: float = 1.0) -> list[dict]:
    """Pre-computed shed per import level (contingency-based load shedding): what the power-management system looks up when the tie opens."""
    out = []
    for p in import_levels_mw:
        j = Island(isl.gens, isl.loads, p_import_mw=p, f_nom=isl.f_nom, load_damping=isl.load_damping, trip_hz=isl.trip_hz)
        need = fast_shed_amount(j, ride_s); ch, got = pick(isl.loads, need)
        out.append({"import_mw": float(p), "required_mw": float(need), "shed_mw": float(got), "loads": [l.name for l in ch], "covered": bool(got >= need - 1e-9)})
    return out
