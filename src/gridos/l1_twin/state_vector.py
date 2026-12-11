"""Layer 1/3 — the Grid State Vector S_t.

S_t = (f, df/dt, |V|, theta, P, Q, THD) per node, built from raw waveform samples.

* ``HarmonicFilter``  — full-cycle DFT phasor estimator.  A one-cycle window rejects every integer
  harmonic (3rd, 5th, 7th ... from inverters) exactly; frequency comes from the phase advance of
  the fundamental between overlapping windows, not from zero crossings, so harmonic distortion does
  not create fake RoCoF.  ``ZeroCrossing`` is kept as the naive reference the tests compare against.
* ``PhaseTracker``    — constant-velocity Kalman filter with a damped acceleration term per signal;
  ``predict(30.0)`` extrapolates the state vector 30 s ahead and ``deviation`` flags a predicted
  phase-angle difference across a line.

Limits (measured in tests/test_spec_part1.py): the predictor has skill on *trends* (load ramps, slow angle
drift: ~15x lower 30 s error than "no change" in the test), none on steps, and on oscillatory signals it only
falls back to the window mean (bounded, not skilful).  It is a trend extrapolator, not a dynamic-model predictor.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import math
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- waveform helpers
def synth_waveform(t: np.ndarray, f: float, v_pk: float = 1.0, phase: float = 0.0,
                   harmonics: dict | None = None, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Test/demo waveform: fundamental + {order: relative amplitude} harmonics + white noise."""
    rng = np.random.default_rng(seed)
    x = v_pk * np.cos(2 * np.pi * f * t + phase)
    for k, a in (harmonics or {}).items():
        x = x + v_pk * a * np.cos(2 * np.pi * k * f * t + 0.7 * k)
    if noise:
        x = x + rng.normal(0.0, noise * v_pk, size=t.shape)
    return x


class ZeroCrossing:
    """Naive frequency estimator (reference): period between consecutive rising zero crossings."""

    @staticmethod
    def frequency(x: np.ndarray, fs: float) -> np.ndarray:
        idx = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
        if len(idx) < 2:
            return np.array([])
        # linear interpolation of each crossing instant
        tc = (idx + (-x[idx] / (x[idx + 1] - x[idx]))) / fs
        return 1.0 / np.diff(tc)


@dataclass
class Phasor:
    mag: float          # peak amplitude of the fundamental
    angle: float        # rad, referenced to the window start
    f: float            # Hz
    rocof: float        # Hz/s
    thd: float          # total harmonic distortion of the window (fraction of fundamental)


class HarmonicFilter:
    """One-cycle sliding DFT at the nominal frequency, corrected for off-nominal frequency.

    For each analysis window of N = fs/f_nom samples the fundamental phasor is
    X = (2/N) sum x[n] e^{-j 2 pi n / N}.  Integer harmonics of f_nom sum to zero over the window;
    off-nominal frequency is tracked from the angle advance between successive windows.
    """

    def __init__(self, fs: float, f_nom: float = None, harmonics_for_thd: tuple = (2, 3, 4, 5, 6, 7, 9, 11, 13),
                 f_smooth_s: float = 0.04):
        f_nom = nominal_frequency() if f_nom is None else f_nom
        self.fs, self.f_nom = fs, f_nom
        self.n = int(round(fs / f_nom))
        if abs(self.n * f_nom - fs) > 1e-6 * fs:
            raise ValueError("fs must be an integer multiple of f_nom (resample first)")
        self._k = np.arange(self.n)
        self._w = np.exp(-2j * np.pi * self._k / self.n)
        self._thd_orders = harmonics_for_thd
        self.f_smooth_s = f_smooth_s

    def _dft(self, seg: np.ndarray, order: int = 1) -> complex:
        return (2.0 / self.n) * np.sum(seg * self._w ** order)

    def run(self, x: np.ndarray, step: int | None = None) -> list[Phasor]:
        """Slide the window by ``step`` samples (default 1/20 cycle = 1 ms at 50 Hz/20 kHz)."""
        step = step or max(1, self.n // 20)
        res: list[Phasor] = []
        ang_prev, t_prev = None, None
        for i in range(0, len(x) - self.n + 1, step):
            seg = x[i:i + self.n]
            X = self._dft(seg)
            t0 = i / self.fs
            ang_abs = float(np.angle(X))            # = 2*pi*f*t0 + phi for x = cos(2*pi*f*t + phi)
            f = self.f_nom
            if ang_prev is not None:
                dang = (ang_abs - ang_prev + math.pi) % (2 * math.pi) - math.pi
                f = dang / (2 * math.pi * (t0 - t_prev))
            ang_rot = (ang_abs - 2 * math.pi * self.f_nom * t0 + math.pi) % (2 * math.pi) - math.pi   # rotating frame at f_nom
            res.append(Phasor(float(abs(X)), ang_rot, f, 0.0, self._thd(seg, abs(X))))
            ang_prev, t_prev = ang_abs, t0
        # smooth frequency with a short moving average, then differentiate for RoCoF
        if len(res) > 3:
            fs_s = self.fs / step
            m = max(1, int(self.f_smooth_s * fs_s))
            fr = np.array([p.f for p in res])
            ker = np.ones(m) / m
            fsm = np.convolve(np.pad(fr, (m - 1, 0), mode="edge"), ker, mode="valid")
            ro = np.gradient(fsm, 1.0 / fs_s)
            for p, f_, r_ in zip(res, fsm, ro):
                p.f, p.rocof = float(f_), float(r_)
        return res

    def _thd(self, seg: np.ndarray, fund: float) -> float:
        if fund <= 1e-12:
            return 0.0
        hk = [abs(self._dft(seg, k)) for k in self._thd_orders if k < self.n // 2]
        return float(math.sqrt(sum(h * h for h in hk)) / fund)


# --------------------------------------------------------------------------- predictive tracker
@dataclass
class _Kalman:
    """State [x, v, a]; acceleration decays with time constant tau_a so long extrapolation stays bounded."""
    q_a: float = 1e-4
    r: float = 1e-2
    tau_a: float = 15.0
    x: np.ndarray = field(default_factory=lambda: np.zeros(3))
    P: np.ndarray = field(default_factory=lambda: np.diag([1.0, 1.0, 1.0]))
    init: bool = False
    resets: int = 0

    def _F(self, dt: float) -> np.ndarray:
        d = math.exp(-dt / self.tau_a)
        # integral of the decaying acceleration over dt
        ia = self.tau_a * (1 - d)
        ia2 = self.tau_a * dt - self.tau_a ** 2 * (1 - d)
        return np.array([[1, dt, ia2], [0, 1, ia], [0, 0, d]])

    def update(self, z: float, dt: float) -> None:
        if not self.init:
            self.x = np.array([z, 0.0, 0.0]); self.init = True
            return
        F = self._F(dt)
        Q = np.diag([0.0, 0.0, self.q_a * dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        S = self.P[0, 0] + self.r
        K = self.P[:, 0] / S
        self.x = self.x + K * (z - self.x[0])
        self.P = self.P - np.outer(K, self.P[0, :])

    def reset(self, level: float) -> None:
        self.x = np.array([level, 0.0, 0.0]); self.P = np.diag([self.r, 1.0, 1.0]); self.resets += 1

    def predict(self, horizon: float) -> float:
        return float((self._F(horizon) @ self.x)[0])


def modal_predict(t: np.ndarray, y: np.ndarray, horizon_s: float, sigma: float, max_modes: int = 6):
    """Matrix-pencil (Hua-Sarkar) fit of  y = trend + sum_k c_k z_k^n  on a uniform resampling of the window, then
    extrapolation ``horizon_s`` ahead.  Poles outside the unit circle are projected onto it (a predictor must not grow).
    Returns (prediction, in-sample residual rms, number of modes) or None when no mode rises above the noise."""
    dt = float(np.median(np.diff(t)))
    n = int(round((t[-1] - t[0]) / dt)) + 1
    tu = t[0] + dt * np.arange(n)
    yu = np.interp(tu, t, y)
    A = np.column_stack([tu - tu[0], np.ones(n)])
    coef, *_ = np.linalg.lstsq(A, yu, rcond=None)
    r = yu - A @ coef
    L = n // 3
    if L < 8:
        return None
    H = np.array([r[i:i + L + 1] for i in range(n - L)])
    _, S, Vh = np.linalg.svd(H, full_matrices=False)
    thr = 1.3 * sigma * (math.sqrt(n - L) + math.sqrt(L + 1))
    M = int(min(np.sum(S > thr), max_modes))
    if M == 0:
        return None
    Vm = Vh[:M].conj().T
    z = np.linalg.eigvals(np.linalg.pinv(Vm[:-1]) @ Vm[1:])
    z = np.where(np.abs(z) > 1, z / np.abs(z), z)
    Z = np.vander(z, n, increasing=True).T
    c, *_ = np.linalg.lstsq(Z, r.astype(complex), rcond=None)
    rms = float(np.sqrt(np.mean((r - np.real(Z @ c)) ** 2)))
    k = n - 1 + horizon_s / dt
    pred = coef[0] * (tu[-1] + horizon_s - tu[0]) + coef[1] + float(np.real(np.sum(c * z ** k)))
    return pred, rms, M


class PhaseTracker:
    """Per-signal predictors for a state vector (angle, frequency, voltage, ...).

    Each signal runs a Kalman trend filter.  A step detector (the last 1.5 s are flat, the 6 s before them are flat too, and the
    two levels differ by more than 8 sigma) restarts the filter at the new level; an oscillation is never flat, so it cannot trigger
    it.  With under 4 s of history the prediction is simply the last level.  A guard decides per signal how to predict: over the last ``window_s`` seconds a straight line is fitted; if the residual
    is within ``osc_k`` x the measurement noise the Kalman trend is used.  Otherwise the signal is oscillatory and a matrix-pencil
    modal fit over ``modal_window_s`` extrapolates the modes (poles projected onto the unit circle); if no mode is identifiable above
    the noise, or the fit leaves a residual above 2 sigma, the window mean is returned.  Unpredictable events (a step *before* it
    happens) stay unpredictable; the filter just re-converges within seconds afterwards (tests/test_spec_part1.py).
    """

    def __init__(self, names: list[str], r: dict | None = None, q_a: dict | None = None, tau_a: float = 3.0,
                 window_s: float = 30.0, osc_k: float = 2.5, default_r: float = 1.0, default_q: float = 1e-8,
                 modal_window_s: float = 60.0):
        self.k = {n: _Kalman(r=(r or {}).get(n, default_r), q_a=(q_a or {}).get(n, default_q), tau_a=tau_a) for n in names}
        self.t_last: float | None = None
        self.window_s, self.osc_k, self.modal_window_s = window_s, osc_k, modal_window_s
        self.last_mode: dict = {}
        self._h = {n: [] for n in names}

    def update(self, t: float, values: dict) -> None:
        dt = 0.0 if self.t_last is None else max(t - self.t_last, 1e-6)
        for n, z in values.items():
            self.k[n].update(float(z), dt)
            h = self._h[n]
            h.append((t, float(z)))
            if self._step(n):
                lvl = float(np.mean([x[1] for x in h[-15:]]))
                self.k[n].reset(lvl)
                h[:] = h[-15:]                                # history before a step says nothing about after it
            while h and t - h[0][0] > max(self.window_s, self.modal_window_s):
                h.pop(0)
        self.t_last = t

    def _step(self, name: str) -> bool:
        h = self._h[name]
        if len(h) < 75:
            return False
        sig = math.sqrt(self.k[name].r)
        last = np.array([x[1] for x in h[-15:]]); prev = np.array([x[1] for x in h[-75:-15]])
        if last.std() > 2 * sig or prev.std() > 2 * sig:
            return False
        return abs(last.mean() - prev.mean()) > 8 * sig

    def mode(self, name: str) -> str:
        h = [x for x in self._h[name] if self._h[name][-1][0] - x[0] <= self.window_s]
        if len(h) < 10:
            return "trend"
        t = np.array([x[0] for x in h]); y = np.array([x[1] for x in h])
        A = np.column_stack([t - t[0], np.ones_like(t)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        rms = float(np.sqrt(np.mean((y - A @ coef) ** 2)))
        return "trend" if rms <= self.osc_k * math.sqrt(self.k[name].r) else "oscillatory"

    def predict(self, horizon_s: float = 30.0) -> dict:
        out = {}
        for n, k in self.k.items():
            if len(self._h[n]) < 40:
                out[n] = float(k.x[0]); self.last_mode[n] = "hold"
                continue
            if self.mode(n) == "trend":
                out[n] = k.predict(horizon_s); self.last_mode[n] = "trend"
                continue
            h = self._h[n]
            t = np.array([x[0] for x in h]); y = np.array([x[1] for x in h])
            sig = math.sqrt(k.r)
            m = modal_predict(t, y, horizon_s, sig) if len(h) >= 40 and t[-1] - t[0] >= 0.8 * self.modal_window_s else None
            if m is not None and m[1] <= 2.0 * sig:
                out[n] = m[0]; self.last_mode[n] = f"modal({m[2]})"
            else:
                out[n] = float(np.mean(y)); self.last_mode[n] = "mean"
        return out

    def rate(self, name: str) -> float:
        return float(self.k[name].x[1])

    def deviation(self, a: str, b: str, horizon_s: float = 30.0) -> float:
        """Predicted difference between two angle signals (phase-angle deviation across a line)."""
        p = self.predict(horizon_s)
        return p[a] - p[b]


def hold_prediction_error(series: np.ndarray, horizon_steps: int) -> float:
    """RMS error of the 'no change' predictor, the baseline the tracker must beat."""
    e = series[horizon_steps:] - series[:-horizon_steps]
    return float(np.sqrt(np.mean(e ** 2)))
