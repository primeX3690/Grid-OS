"""Monte Carlo disturbance harness: random solar/wind variability against a single-area frequency model, with and without fast storage response.

Disturbance per seed (all random draws from one ``numpy`` generator, so a seed number reproduces a run exactly):
* turbulence: AR(1) noise on renewable output (std ``sigma_pu`` of system base, correlation time ``tau_turb_s``)
* cloud events (solar): Poisson arrivals, each a ramp DOWN by ``cloud_depth_pu`` over ``cloud_ramp_s`` then recovery over ``cloud_recover_s``
* gust drop-out (wind): Poisson arrivals, a step-like loss of ``gust_loss_pu`` for ``gust_hold_s``
* one optional unit trip per run (``unit_trip_prob``)

Model (per unit on system base): 2H d(df)/dt = Pm + Pbess - Pdist - D*df ; governor first order with droop and ramp-limited headroom; AGC integral (slow, deadband);
BESS droop ``K_b`` to +-``bess_mw``, with an energy budget. The comparison is paired (same seeds, same disturbance) so differences are caused by the storage response only.
The model has no UFLS action and no generator trips: a nadir below ~47.5 Hz means "this grid would have collapsed" (``p_below_47_5``), not a number to read as a frequency.
Outputs are distributions (p50/p95/p99/worst) and the probability of crossing the UFLS threshold; nothing here is a prediction for a real grid: inertia, headroom and
disturbance sizes are inputs.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class MCConfig:
    n: int = 200
    t_end_s: float = 600.0
    dt: float = 0.1
    f_nom: float = _dc_field(default_factory=nominal_frequency)
    h_s: float = 3.5                 # system inertia constant on system base (low = high inverter share)
    droop: float = 0.05
    tau_g_s: float = 6.0
    headroom_pu: float = 0.15
    load_damping: float = 1.0
    re_share: float = 0.40           # renewable share of load at the start (for scaling the disturbance)
    sigma_pu: float = 0.004          # turbulence std, pu of system base
    tau_turb_s: float = 20.0
    cloud_rate_per_h: float = 4.0
    cloud_depth_pu: float = 0.08
    cloud_ramp_s: float = 25.0
    cloud_recover_s: float = 90.0
    gust_rate_per_h: float = 2.0
    gust_loss_pu: float = 0.04
    gust_hold_s: float = 40.0
    unit_trip_prob: float = 0.3
    unit_trip_pu: float = 0.05
    agc_ki: float = 0.03             # pu/s per pu of frequency error beyond deadband (secondary control)
    agc_deadband_hz: float = 0.02
    ufls_hz: float = 49.0
    bess_mw_pu: float = 0.0          # BESS power, pu of system base (0 = none)
    bess_kb: float = 20.0            # BESS droop gain: power (pu of system base) per pu frequency deviation, so a 5 % BESS saturates at 0.25 % = 0.125 Hz
    bess_db_hz: float = 0.03
    bess_energy_pu_h: float = 0.05   # energy, pu*hours


def _disturbance(cfg: MCConfig, rng: np.random.Generator) -> np.ndarray:
    n_steps = int(cfg.t_end_s / cfg.dt); t = np.arange(n_steps) * cfg.dt
    d = np.zeros(n_steps)
    a = np.exp(-cfg.dt / cfg.tau_turb_s); x = 0.0; s = cfg.sigma_pu * np.sqrt(1 - a * a)
    noise = rng.normal(0, s, n_steps)
    for k in range(n_steps):
        x = a * x + noise[k]; d[k] = x
    for rate, depth, up, hold, dn in ((cfg.cloud_rate_per_h, cfg.cloud_depth_pu, cfg.cloud_ramp_s, 0.0, cfg.cloud_recover_s),
                                      (cfg.gust_rate_per_h, cfg.gust_loss_pu, 2.0, cfg.gust_hold_s, 20.0)):
        m = rng.poisson(rate * cfg.t_end_s / 3600.0)
        for t0 in rng.uniform(0, cfg.t_end_s * 0.9, m):
            shape = np.interp(t, [t0, t0 + up, t0 + up + hold, t0 + up + hold + dn], [0, depth, depth, 0], left=0, right=0)
            d += shape
    if rng.random() < cfg.unit_trip_prob:
        d += np.where(t > rng.uniform(30, cfg.t_end_s * 0.8), cfg.unit_trip_pu, 0.0)
    return d


def run(cfg: MCConfig, seed0: int = 1) -> dict:
    n_steps = int(cfg.t_end_s / cfg.dt)
    D = np.stack([_disturbance(cfg, np.random.default_rng(seed0 + i)) for i in range(cfg.n)])          # (n, steps)  pu of system base, + = generation lost
    n = cfg.n
    df = np.zeros(n); pm = np.zeros(n); agc = np.zeros(n); e_used = np.zeros(n); soc = np.full(n, 0.5 * cfg.bess_energy_pu_h)
    nadir = np.zeros(n); zenith = np.zeros(n); rocof = np.zeros(n); t_ufls = np.zeros(n); bess_peak = np.zeros(n); e_throughput = np.zeros(n)
    db = cfg.agc_deadband_hz / cfg.f_nom; bdb = cfg.bess_db_hz / cfg.f_nom
    dfs_prev = df.copy()
    for k in range(n_steps):
        fe = df
        tgt = np.clip(-df / cfg.droop + agc, -1.0, cfg.headroom_pu)                      # pu: governor + AGC set-point change
        pm += (tgt - pm) * cfg.dt / cfg.tau_g_s
        # AGC: integral on frequency error outside the deadband (single area, no tie)
        err = np.where(np.abs(fe) > db, fe - np.sign(fe) * db, 0.0)
        agc = np.clip(agc - cfg.agc_ki * err * cfg.dt * 50.0, -1.0, cfg.headroom_pu)
        if cfg.bess_mw_pu > 0:
            x = np.where(np.abs(df) > bdb, df - np.sign(df) * bdb, 0.0)
            pb = np.clip(-cfg.bess_kb * x, -cfg.bess_mw_pu, cfg.bess_mw_pu)
            e_step = pb * cfg.dt / 3600.0                                              # pu*h delivered (+) or absorbed (-)
            ok_d = (pb > 0) & (soc - e_step <= 1e-9); ok_c = (pb < 0) & (soc - e_step >= cfg.bess_energy_pu_h)
            pb = np.where(ok_d | ok_c, 0.0, pb); e_step = pb * cfg.dt / 3600.0
            soc -= e_step; e_throughput += np.abs(e_step); bess_peak = np.maximum(bess_peak, np.abs(pb))
        else:
            pb = 0.0
        ddf = (pm + pb - D[:, k] - cfg.load_damping * df * 1.0) / (2 * cfg.h_s)
        df = df + ddf * cfg.dt
        nadir = np.minimum(nadir, df); zenith = np.maximum(zenith, df)
        rocof = np.minimum(rocof, (df - dfs_prev) / cfg.dt); dfs_prev = df.copy()
        t_ufls += np.where(df * cfg.f_nom + cfg.f_nom < cfg.ufls_hz, cfg.dt, 0.0)
    f_nadir = cfg.f_nom * (1 + nadir)
    q = lambda a, p: float(np.percentile(a, p))
    return {"n": n, "seed0": seed0, "bess_mw_pu": cfg.bess_mw_pu,
            "nadir_hz": {"p50": q(f_nadir, 50), "p5": q(f_nadir, 5), "p1": q(f_nadir, 1), "worst": float(f_nadir.min())},
            "max_rocof_hz_s": {"p50": q(rocof * cfg.f_nom, 50), "p95": q(rocof * cfg.f_nom, 5), "worst": float((rocof * cfg.f_nom).min())},
            "p_below_ufls": float(np.mean(t_ufls > 0)), "p_below_47_5": float(np.mean(f_nadir < 47.5)), "time_below_ufls_s_mean": float(t_ufls.mean()),
            "bess_peak_pu_p95": q(bess_peak, 95), "bess_throughput_pu_h_mean": float(e_throughput.mean()),
            "_nadir": f_nadir}


def compare(cfg: MCConfig | None = None, bess_mw_pu: float = 0.05, seed0: int = 1) -> dict:
    cfg = cfg or MCConfig()
    base = run(replace(cfg, bess_mw_pu=0.0), seed0); ffr = run(replace(cfg, bess_mw_pu=bess_mw_pu), seed0)
    paired = ffr["_nadir"] - base["_nadir"]
    for r in (base, ffr):
        r.pop("_nadir")
    return {"config": {"n": cfg.n, "t_end_s": cfg.t_end_s, "h_s": cfg.h_s, "re_share": cfg.re_share, "bess_mw_pu": bess_mw_pu},
            "no_storage": base, "with_storage": ffr,
            "paired_nadir_gain_hz": {"mean": float(paired.mean()), "p5": float(np.percentile(paired, 5)), "min": float(paired.min())}}
