"""AI data-centre pulse load smoothing and captive-renewable firming (design note, data-centre use case).

Synchronised GPU training draws power in a compute/communication rhythm (period ~0.5-3 s, depth tens of percent) with step changes at job
start, stop and checkpoint. This module (a) generates such a load at 10 ms resolution (an ASSUMED shape: parameters, not a measured
trace), (b) smooths what the grid sees with a storage filter (power, energy, ramp limit, SoC recovery) and, as the alternative, with
GPU-side power smoothing (a floor with the energy it wastes counted), (c) measures ramp, step, spectral energy in the oscillation band
and the aggregate frequency effect on a swing-equation model, (d) sizes the storage, and (e) simulates captive solar+wind+storage
firming with a grid tie / diesel backup to measure availability instead of asserting it.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PulseJob:
    p_idle_mw: float = 20.0
    p_high_mw: float = 100.0
    p_low_mw: float = 55.0          # communication / all-reduce phase
    period_s: float = 1.5
    duty: float = 0.7               # fraction of the period at p_high
    start_s: float = 2.0
    stop_s: float | None = None
    checkpoint_every_s: float = 0.0  # 0 = none
    checkpoint_len_s: float = 3.0
    checkpoint_mw: float = 35.0
    edge_s: float = 0.05            # rise/fall time of each transition


def generate_load(job: PulseJob, seconds: float, dt: float = 0.01) -> np.ndarray:
    n = int(seconds / dt); t = np.arange(n) * dt
    ph = (t - job.start_s) % job.period_s
    base = np.where(ph < job.duty * job.period_s, job.p_high_mw, job.p_low_mw)
    p = np.where(t < job.start_s, job.p_idle_mw, base)
    if job.stop_s is not None:
        p = np.where(t >= job.stop_s, job.p_idle_mw, p)
    if job.checkpoint_every_s > 0:
        k = (t - job.start_s) % job.checkpoint_every_s
        p = np.where((t > job.start_s) & (k < job.checkpoint_len_s) & ((job.stop_s is None) | (t < (job.stop_s or 1e18))), job.checkpoint_mw, p)
    # finite edges: moving average over edge_s
    w = max(int(job.edge_s / dt), 1)
    if w > 1:
        k = np.ones(w) / w
        p = np.convolve(np.concatenate([np.full(w, p[0]), p]), k, mode="same")[w:]
    return p


@dataclass
class Storage:
    power_mw: float = 60.0
    energy_mwh: float = 2.0
    eta: float = 0.97               # one way
    soc0: float = 0.5
    soc_min: float = 0.1
    soc_max: float = 0.9


def smooth_with_storage(load: np.ndarray, st: Storage, dt: float = 0.01, ramp_mw_s: float = 5.0, tau_s: float = 20.0, recovery_gain: float = 0.5) -> dict:
    """Grid power g follows a slowly varying target (rate-limited, with SoC recovery); storage supplies load - g within its limits."""
    n = len(load); g = np.zeros(n); b = np.zeros(n); soc = st.soc0 * st.energy_mwh
    ssoc = np.zeros(n); prev = float(load[0]); sat = 0
    # target: exponential moving average of load (time constant tau) -> the grid sees the mean, the battery the deviation
    a = dt / tau_s; avg = float(load[0])
    e_mid = 0.5 * (st.soc_min + st.soc_max) * st.energy_mwh
    for i in range(n):
        avg += a * (load[i] - avg)
        # SoC recovery: ask the grid for a little more/less to pull SoC to the middle
        tgt = avg + recovery_gain * (e_mid - soc) / max(st.energy_mwh, 1e-9) * st.power_mw * 0.2
        gi = min(max(tgt, prev - ramp_mw_s * dt), prev + ramp_mw_s * dt)
        need = load[i] - gi                      # + discharge, - charge
        if need > 0:
            p = min(need, st.power_mw, max(soc - st.soc_min * st.energy_mwh, 0.0) * st.eta / (dt / 3600.0))
            soc -= p / st.eta * dt / 3600.0
        else:
            p = -min(-need, st.power_mw, max(st.soc_max * st.energy_mwh - soc, 0.0) / st.eta / (dt / 3600.0))
            soc += -p * st.eta * dt / 3600.0
        if abs(need - p) > 1e-6:
            sat += 1
        g[i] = load[i] - p; b[i] = p; prev = g[i]; ssoc[i] = soc / st.energy_mwh
    return {"grid_mw": g, "storage_mw": b, "soc": ssoc, "saturated_steps": sat}


def smooth_with_gpu_floor(load: np.ndarray, floor_frac: float = 0.8) -> dict:
    """GPU-side power smoothing: the load never goes below floor_frac * its running peak; the extra energy is burnt as heat."""
    peak = float(load.max()); fl = floor_frac * peak
    g = np.maximum(load, fl)
    return {"grid_mw": g, "wasted_mwh": float((g - load).sum() * 0.01 / 3600.0)}


def metrics(p: np.ndarray, dt: float = 0.01, band_hz=(0.1, 20.0), skip_s: float = 1.0) -> dict:
    p = p[int(skip_s / dt):]
    d = np.diff(p) / dt
    f = np.fft.rfftfreq(len(p), dt); x = np.abs(np.fft.rfft(p - p.mean())) / len(p)
    band = (f >= band_hz[0]) & (f <= band_hz[1])
    return {"max_ramp_mw_s": float(np.abs(d).max()), "max_step_100ms_mw": float(np.max(np.abs(p[10:] - p[:-10]))) if len(p) > 10 else 0.0,
            "band_rms_mw": float(np.sqrt(2.0 * np.sum(x[band] ** 2))), "peak_to_peak_mw": float(p.max() - p.min())}


def frequency_effect(load: np.ndarray, dt: float = 0.01, s_system_mw: float = 5000.0, h_s: float = 4.0, d_pu: float = 1.0, f0: float = None,
                     droop: float = 0.05, tg_s: float = 5.0) -> dict:
    """Single-machine equivalent with a droop governor: 2H/f0 d(df)/dt = Pm - dP - D*df/f0 (per unit on s_system_mw), Pm following -df/(f0*R)
    through a first-order lag tg. Illustrative system (a weak 5 GW island by default), not a model of any real grid."""
    f0 = nominal_frequency() if f0 is None else f0
    n = len(load); df = np.zeros(n); x = 0.0; pm = 0.0; dp = (load - load[0]) / s_system_mw
    for i in range(n):
        pm += dt * ((-x / f0 / droop) - pm) / tg_s
        x += dt * (f0 / (2 * h_s)) * (pm - dp[i] - d_pu * x / f0)
        df[i] = x
    rocof = np.abs(np.diff(df)) / dt
    return {"max_dev_hz": float(np.abs(df).max()), "max_rocof_hz_s": float(rocof.max())}


def size_storage(load: np.ndarray, dt: float = 0.01, ramp_mw_s: float = 5.0, tau_s: float = 20.0, eta: float = 0.97) -> dict:
    """Smallest (power, energy) from a search: power from the largest deviation from the slow average, energy from the integrated deviation,
    then checked by simulation (no saturation)."""
    a = dt / tau_s; avg = np.zeros(len(load)); m = float(load[0])
    for i, v in enumerate(load):
        m += a * (v - m); avg[i] = m
    dev = load - avg
    p_need = float(np.abs(dev).max())
    cum = np.cumsum(dev) * dt / 3600.0
    e_swing = float(cum.max() - cum.min())
    best = None
    for pf in (1.0, 1.1, 1.25, 1.5):
        for ef in (1.0, 1.5, 2.0, 3.0, 5.0):
            e = max(e_swing * ef / 0.8, 0.01)
            r = smooth_with_storage(load, Storage(power_mw=p_need * pf, energy_mwh=e, eta=eta), dt, ramp_mw_s, tau_s)
            if r["saturated_steps"] == 0:
                cand = (p_need * pf, e)
                if best is None or cand[0] * 0.3 + cand[1] < best[0] * 0.3 + best[1]:
                    best = cand
                break
    return {"power_mw_needed": p_need, "energy_swing_mwh": e_swing, "chosen_power_mw": None if best is None else best[0], "chosen_energy_mwh": None if best is None else best[1]}


# ------------------------------------------------------------------------------------ captive renewables firming
@dataclass
class Campus:
    load_mw: float = 100.0
    solar_mw: float = 250.0
    wind_mw: float = 80.0
    bess_mw: float = 100.0
    bess_mwh: float = 400.0
    eta: float = 0.95
    grid_tie_mw: float = 0.0            # 0 = islanded
    grid_for_h: float = 2000.0          # mean time between grid outages (h) when tied
    grid_mttr_h: float = 3.0
    diesel_mw: float = 0.0
    diesel_start_ok: float = 0.98       # probability a start succeeds
    diesel_fuel_h: float = 48.0


def firming_year(c: Campus, hours: int = 8760, seed: int = 0) -> dict:
    from gridos.l5_intel.forecast_ext import pv_power, synthetic_weather, wind_power
    rng = np.random.default_rng(seed)
    w = synthetic_weather(hours, seed=seed)
    ren = pv_power(w["ghi"], w["temp_c"], c.solar_mw) + wind_power(w["wind_ms"], c.wind_mw)
    soc = 0.8 * c.bess_mwh; unserved = 0.0; out_h = 0; grid_up = True; diesel_left = c.diesel_fuel_h
    imp = exp = curt = 0.0; diesel_e = 0.0
    for h in range(hours):
        if c.grid_tie_mw > 0:
            if grid_up and rng.random() < 1.0 / c.grid_for_h:
                grid_up = False
            elif (not grid_up) and rng.random() < 1.0 / c.grid_mttr_h:
                grid_up = True; diesel_left = c.diesel_fuel_h
        net = ren[h] - c.load_mw
        if net >= 0:
            ch = min(net, c.bess_mw, (c.bess_mwh - soc) / c.eta)
            soc += ch * c.eta; rest = net - ch
            if c.grid_tie_mw > 0 and grid_up:
                e = min(rest, c.grid_tie_mw); exp += e; rest -= e
            curt += rest
        else:
            need = -net
            d = min(need, c.bess_mw, soc * c.eta)
            soc -= d / c.eta; need -= d
            if need > 1e-9 and c.grid_tie_mw > 0 and grid_up:
                i = min(need, c.grid_tie_mw); imp += i; need -= i
            if need > 1e-9 and c.diesel_mw > 0 and diesel_left > 0 and rng.random() < c.diesel_start_ok:
                g = min(need, c.diesel_mw); diesel_e += g; need -= g; diesel_left -= 1
            if need > 1e-6:
                unserved += need; out_h += 1
    return {"hours": hours, "availability": 1.0 - out_h / hours, "unserved_mwh": unserved, "unserved_h": out_h, "renewable_mwh": float(ren.sum()),
            "curtailed_mwh": curt, "grid_import_mwh": imp, "grid_export_mwh": exp, "diesel_mwh": diesel_e, "load_mwh": c.load_mw * hours}


def nines(avail: float) -> float:
    return float("inf") if avail >= 1.0 else -math.log10(1.0 - avail)


# ---------------------------------------------------------------- US pack: AI-cluster step-load absorption at the utility POI
def required_storage_for_step(step_mw: float, ramp_limit_mw_s: float, margin: float = 1.2) -> dict:
    """Minimum BESS/UPS to hold the POI ramp to ``ramp_limit_mw_s`` through a step of ``step_mw``: power = step (the buffer must carry the part of the step
    the grid is not allowed to see at t=0), energy = step^2 / (2 * ramp) while the grid ramps linearly, times a margin."""
    t_ramp = abs(step_mw) / ramp_limit_mw_s
    e_mwh = step_mw ** 2 / (2.0 * ramp_limit_mw_s) / 3600.0
    return {"power_mw": abs(step_mw) * margin, "energy_mwh": e_mwh * margin, "ramp_time_s": t_ramp}


def absorb_gpu_step(load: np.ndarray, st: Storage, dt: float = 0.01, ramp_limit_mw_s: float = 5.0, tau_s: float = 5.0, poi_mva: float = 500.0) -> dict:
    """Ramp-smooth a 100 MW+ GPU-cluster load with the grid-forming BESS/UPS and report what the utility POI sees, plus the
    equivalent virtual inertia the buffer provides: H_eq = P_bess * tau / (2 * S_poi) (a first-order grid-forming buffer with time constant tau
    behaves like a machine of that inertia towards fast load changes). Frequency-event inertia from the *system* is separate (see freq_aggregate)."""
    r = smooth_with_storage(load, st, dt, ramp_mw_s=ramp_limit_mw_s, tau_s=tau_s)
    g = r["grid_mw"]
    ramp = float(np.max(np.abs(np.diff(g))) / dt) if len(g) > 1 else 0.0
    return {**r, "poi_max_ramp_mw_s": ramp, "load_max_ramp_mw_s": float(np.max(np.abs(np.diff(load))) / dt), "h_equivalent_s": st.power_mw * tau_s / (2.0 * poi_mva),
            "ramp_limit_met": bool(ramp <= ramp_limit_mw_s * 1.02), "storage_min_soc": float(np.min(r["soc"]))}
