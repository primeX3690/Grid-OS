"""Aggregate (single-machine) frequency model with one equivalent governor chain — the model a disturbance record can be fitted to and validated against.

    2 H S d(dw)/dt = P_gov - P_loss - D_mw * dw_hz ...   (all MW, dw in pu)
    governor:  v' = (clip(-dw / R * S, 0, headroom) - v) / tau_g ;  turbine:  p' = (v - p) / tau_t
Parameters are those a record can identify: inertia H (s on S), total frequency characteristic of load + generator damping `damping_mw_per_hz`, droop gain, headroom, lags, UFLS.
`fit` (least squares on the record, nadir and ROCOF weighted) returns the parameters with their sensitivity-based standard errors, and `validate` reports the metrics that
decide whether the model describes the system: nadir error (Hz), time-to-nadir error (s), initial ROCOF error (%), final-frequency error (Hz), RMSE (Hz).
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class AggregateParams:
    s_mw: float = 6200.0                 # base (online capacity)
    h_s: float = 4.5                     # inertia constant on s_mw
    droop: float = 0.05
    headroom_mw: float = 600.0
    tau_g_s: float = 0.2
    tau_t_s: float = 0.5
    damping_mw_per_hz: float = 150.0     # load + generator damping (~ 1.5 %/% of a 5900 MW demand at 50 Hz is 177 MW/Hz)
    f0: float = _dc_field(default_factory=nominal_frequency)
    ufls: tuple = ()                     # ((threshold Hz, MW shed), ...)
    ufls_delay_s: float = 0.15


def simulate(p: AggregateParams, loss_mw: float, t_end: float = 40.0, dt: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    n = int(round(t_end / dt)) + 1
    t = np.arange(n) * dt
    f = np.empty(n)
    dw, v, pt, shed = 0.0, 0.0, 0.0, 0.0
    pend: dict = {}
    ag, at = 1 - np.exp(-dt / max(p.tau_g_s, 1e-6)), (1 - np.exp(-dt / p.tau_t_s) if p.tau_t_s > 1e-6 else 1.0)
    for i in range(n):
        f[i] = p.f0 * (1 + dw)
        tgt = float(np.clip(-dw / p.droop * p.s_mw, 0.0, p.headroom_mw))
        v += ag * (tgt - v)
        pt += at * (v - pt)
        for thr, mw in p.ufls:
            if f[i] < thr and thr not in pend:
                pend[thr] = t[i] + p.ufls_delay_s
            if thr in pend and pend[thr] is not None and t[i] >= pend[thr]:
                shed += mw
                pend[thr] = None
        dw += dt * (pt - loss_mw + shed - p.damping_mw_per_hz * p.f0 * dw) / (2 * p.h_s * p.s_mw)
    return t, f


def metrics(t: np.ndarray, f: np.ndarray, f0: float = None, rocof_window_s: float = 0.5) -> dict:
    f0 = nominal_frequency() if f0 is None else f0
    i = int(np.argmin(f)) if f[np.argmin(f)] < f0 else int(np.argmax(f))
    w = t <= t[0] + rocof_window_s
    slope = float(np.polyfit(t[w], f[w], 1)[0]) if w.sum() >= 3 else float("nan")
    tail = t >= t[-1] - min(5.0, 0.1 * (t[-1] - t[0]))
    return {"nadir_hz": float(f[i]), "t_nadir_s": float(t[i] - t[0]), "rocof_hz_s": slope, "final_hz": float(np.mean(f[tail]))}


def validate(p: AggregateParams, record_t: np.ndarray, record_f: np.ndarray, loss_mw: float, limits: dict | None = None) -> dict:
    """Simulate with p for the recorded loss and compare with the record (time axis starts at the disturbance)."""
    lim = {"nadir_hz": 0.05, "rocof_pct": 20.0, "final_hz": 0.05, "t_nadir_s": 1.0, **(limits or {})}
    t0 = record_t - record_t[0]
    ts, fs = simulate(p, loss_mw, t_end=float(t0[-1]), dt=0.02)
    fm = np.interp(t0, ts, fs)
    mr, mm = metrics(t0, record_f, p.f0), metrics(t0, fm, p.f0)
    err = {"nadir_hz": mm["nadir_hz"] - mr["nadir_hz"], "t_nadir_s": mm["t_nadir_s"] - mr["t_nadir_s"], "final_hz": mm["final_hz"] - mr["final_hz"],
           "rocof_pct": 100.0 * (mm["rocof_hz_s"] - mr["rocof_hz_s"]) / (abs(mr["rocof_hz_s"]) + 1e-12), "rmse_hz": float(np.sqrt(np.mean((fm - record_f) ** 2)))}
    ok = {k: abs(err[k]) <= lim[k] for k in ("nadir_hz", "rocof_pct", "final_hz", "t_nadir_s")}
    return {"record": mr, "model": mm, "error": err, "limits": lim, "pass": ok, "valid": all(ok.values())}


def fit(p0: AggregateParams, record_t: np.ndarray, record_f: np.ndarray, loss_mw: float, free: tuple = ("h_s", "headroom_mw", "damping_mw_per_hz", "tau_g_s")) -> dict:
    """Least-squares fit of the free parameters to the record (log-parameters keep them positive). Returns fitted params, RMSE before/after and standard errors from the Jacobian."""
    t0 = record_t - record_t[0]
    scale = {"h_s": 1.0, "headroom_mw": 100.0, "damping_mw_per_hz": 100.0, "tau_g_s": 0.1, "tau_t_s": 0.1}

    def make(x):
        return replace(p0, **{k: float(np.exp(xi)) * scale[k] for k, xi in zip(free, x)})

    def resid(x):
        ts, fs = simulate(make(x), loss_mw, t_end=float(t0[-1]), dt=0.05)
        r = np.interp(t0, ts, fs) - record_f
        w = np.where(t0 < 10.0, 3.0, 1.0)                              # the first seconds carry the inertia and primary response
        return r * w
    x0 = np.array([np.log(getattr(p0, k) / scale[k]) for k in free])
    before = float(np.sqrt(np.mean(resid(x0) ** 2)))
    sol = least_squares(resid, x0, method="trf", x_scale=1.0, diff_step=1e-3, max_nfev=60)
    J = sol.jac
    dof = max(len(record_f) - len(free), 1)
    cov = np.linalg.pinv(J.T @ J) * (2 * sol.cost / dof)
    flat = np.linalg.norm(J, axis=0) < 1e-6 * max(float(np.linalg.norm(J, axis=0).max()), 1e-30)       # a parameter the record does not respond to at all (zero sensitivity)
    for i in np.where(flat)[0]:
        cov[i, :], cov[:, i] = 0.0, 0.0
        cov[i, i] = float("inf")
    pf = make(sol.x)
    return {"params": pf, "rmse_before": before, "rmse_after": float(np.sqrt(np.mean(resid(sol.x) ** 2))),
            "rel_std_err": {k: float(np.sqrt(max(cov[i, i], 0.0))) for i, k in enumerate(free)}, "success": bool(sol.success),
            "identifiable": {k: bool(np.sqrt(max(cov[i, i], 0.0)) < 0.5) for i, k in enumerate(free)}}      # relative std error (log-parameter) >= 0.5: the record cannot pin it down (e.g. headroom that never binds)


def synthetic_record(p: AggregateParams, loss_mw: float, t_end: float = 40.0, noise_hz: float = 0.003, seed: int = 0, step: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """A fake 'measurement' (model + measurement noise) for tests and templates. It is synthetic by construction and must never be passed off as a recorded event."""
    t, f = simulate(p, loss_mw, t_end)
    k = int(round(step / 0.02))
    rng = np.random.default_rng(seed)
    return t[::k], f[::k] + rng.normal(0, noise_hz, len(t[::k]))


def entsoe_reference_params(h_s: float = 5.0) -> AggregateParams:
    """Continental Europe as the published standard describes it: FCR 3000 MW, full activation in 30 s (first-order lag tau 10 s ~ 95 % at 30 s), 15,000 MW/Hz of FCR (3000 MW over
    the 200 mHz band) + load self-regulation making the total ~19,500 MW/Hz. The inertia is NOT a published figure here: it is the parameter you sweep. S = 300 GW online."""
    s = 300_000.0
    return AggregateParams(s_mw=s, h_s=h_s, droop=s / (15_000.0 * 50.0), headroom_mw=3000.0, tau_g_s=10.0, tau_t_s=0.0, damping_mw_per_hz=4_500.0, f0=50.0)


def entsoe_reference_incident(h_s: float = 5.0, loss_mw: float = 3000.0, t_end: float = 120.0) -> dict:
    """The 3000 MW reference incident against the standard's own limits: quasi-steady deviation = loss / 19,500 MW/Hz = 154 mHz (limit 200 mHz) and maximum instantaneous deviation
    (the nadir) below 800 mHz. The nadir may pass 200 mHz transiently — 200 mHz is the steady-state limit — and it depends on the inertia and FCR activation shape, which are assumptions
    here. This checks that the model reproduces the design intent of the standard (published numbers); it is not a comparison with a recorded event."""
    p = entsoe_reference_params(h_s)
    t, f = simulate(p, loss_mw, t_end=t_end, dt=0.05)
    m = metrics(t, f, p.f0)
    return {"nadir_dev_mhz": round(1000 * (p.f0 - m["nadir_hz"]), 1), "t_nadir_s": round(m["t_nadir_s"], 1), "steady_dev_mhz": round(1000 * (p.f0 - m["final_hz"]), 1),
            "expected_steady_mhz": round(1000 * loss_mw / 19_500.0, 1), "rocof_hz_s": round(m["rocof_hz_s"], 4), "steady_within_200mhz": (p.f0 - m["final_hz"]) <= 0.2,
            "within_800mhz": (p.f0 - m["nadir_hz"]) <= 0.8}


# ---------------------------------------------------------------- EU pack: RoCoF protection + fast synthetic inertia (<200 ms)
class RocofRelay:
    """Loss-of-mains / RoCoF relay: trips when |df/dt| over a sliding ``window_s`` exceeds ``limit_hz_s`` continuously for ``delay_s``.
    ENTSO-E RfG requires generators to ride through 2 Hz/s over 500 ms; typical LoM settings are 1-1.5 Hz/s (EU grid-code YAML sets the number)."""

    def __init__(self, limit_hz_s: float = 2.0, window_s: float = 0.5, delay_s: float = 0.0):
        self.limit, self.window, self.delay = limit_hz_s, window_s, delay_s
        self.t0: float | None = None

    def scan(self, t: np.ndarray, f: np.ndarray) -> dict:
        w = max(int(round(self.window / (t[1] - t[0]))), 2)
        for i in range(w, len(t)):
            r = (f[i] - f[i - w]) / (t[i] - t[i - w])
            if abs(r) > self.limit:
                self.t0 = t[i] if self.t0 is None else self.t0
                if t[i] - self.t0 >= self.delay:
                    return {"trip": True, "t_s": float(t[i]), "rocof_hz_s": float(r)}
            else:
                self.t0 = None
        return {"trip": False, "t_s": None, "rocof_hz_s": float(np.max(np.abs(np.diff(f) / np.diff(t))))}


def synthetic_inertia_response_time_s(delay_s: float, tau_s: float) -> float:
    """Time to 90 % of the commanded power after a df/dt step: dead time + first-order filter (2.2 tau). Requirement here: < 0.2 s."""
    return delay_s + 2.2 * tau_s


def simulate_with_synthetic_inertia(p: AggregateParams, loss_mw: float, si_mva: float, h_syn_s: float, si_max_mw: float, delay_s: float = 0.08, tau_si_s: float = 0.03,
                                    t_end: float = 40.0, dt: float = 0.02, si_duration_s: float = 10.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``simulate`` plus a grid-forming / wind / HVDC synthetic-inertia source: P_si = -2 H_syn S_si d(omega)/dt (pu), delayed, filtered, limited to ``si_max_mw``
    and released after ``si_duration_s`` (its energy buffer). Returns (t, f, P_si)."""
    from collections import deque
    n = int(round(t_end / dt)) + 1
    t = np.arange(n) * dt
    f, psi_out = np.empty(n), np.zeros(n)
    dw, v, pt, shed, psi = 0.0, 0.0, 0.0, 0.0, 0.0
    ag, at = 1 - np.exp(-dt / max(p.tau_g_s, 1e-6)), (1 - np.exp(-dt / p.tau_t_s) if p.tau_t_s > 1e-6 else 1.0)
    asi = 1 - np.exp(-dt / max(tau_si_s, 1e-6))
    lag = max(int(round(delay_s / dt)), 0)
    hist = deque([0.0] * (lag + 1), maxlen=lag + 1)
    pend: dict = {}
    for i in range(n):
        f[i] = p.f0 * (1 + dw)
        tgt = float(np.clip(-dw / p.droop * p.s_mw, 0.0, p.headroom_mw))
        v += ag * (tgt - v)
        pt += at * (v - pt)
        for thr, mw in p.ufls:
            if f[i] < thr and thr not in pend:
                pend[thr] = t[i] + p.ufls_delay_s
            if thr in pend and pend[thr] is not None and t[i] >= pend[thr]:
                shed += mw
                pend[thr] = None
        ddw = (pt - loss_mw + shed + psi - p.damping_mw_per_hz * p.f0 * dw) / (2 * p.h_s * p.s_mw)
        hist.append(ddw)
        cmd = float(np.clip(-2.0 * h_syn_s * si_mva * hist[0], -si_max_mw, si_max_mw)) if t[i] < si_duration_s else 0.0
        psi += asi * (cmd - psi)
        psi_out[i] = psi
        dw += dt * ddw
    return t, f, psi_out
