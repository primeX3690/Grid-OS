"""Resynchronisation of an islanded microgrid with the main grid: phase-locked loop, sync-check and the slip-control that closes the breaker (design note, Act 6).

* ``SrfPll``: three-phase synchronous-reference-frame PLL (abc -> alpha/beta -> dq, PI on the q axis), discrete at the sampling rate. Tracks the grid angle and frequency.
* ``sync_check``: ANSI 25 conditions: voltage difference, frequency difference (slip) and phase angle inside windows at the breaker. The breaker needs time to close, so the
  command is released when the PREDICTED angle at the closing instant, dphi + 360 * df * t_close, is inside the window.
* ``resync``: the island's grid-forming source adjusts its frequency set-point (a PI on the angle error plus feed-forward of the slip) until the island follows the grid, then the
  check releases the close. A close with a large angle is reported as the inrush it would cause (a current of about 2 sin(dphi/2) per unit over the tie reactance).
Pure software models of the control law; relays, breaker times and the converter's own PLL are hardware and are parameters here.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import math
from dataclasses import dataclass

import numpy as np


class SrfPll:
    def __init__(self, fs: float = 10_000.0, f_nom: float = None, kp: float = 90.0, ki: float = 4000.0):
        f_nom = nominal_frequency() if f_nom is None else f_nom
        self.fs, self.f_nom, self.kp, self.ki = fs, f_nom, kp, ki
        self.theta = 0.0; self.integ = 0.0; self.w = 2 * math.pi * f_nom

    def step(self, va: float, vb: float, vc: float) -> tuple[float, float]:
        alpha = (2 * va - vb - vc) / 3.0; beta = (vb - vc) / math.sqrt(3.0)
        c, s = math.cos(self.theta), math.sin(self.theta)
        vq = alpha * c + beta * s                                              # = sin(theta_in - theta): locks theta to the phase of the sine reference va
        vq_n = vq / max(math.hypot(alpha, beta), 1e-6)                      # amplitude-normalised error
        self.integ += self.ki * vq_n / self.fs
        dw = self.kp * vq_n + self.integ
        self.w = 2 * math.pi * self.f_nom + dw
        self.theta = (self.theta + self.w / self.fs) % (2 * math.pi)
        return self.theta, self.w / (2 * math.pi)


def three_phase(f_hz: float, phase_rad: float, amp: float, n: int, fs: float, f_step: tuple | None = None) -> np.ndarray:
    """(n, 3) samples; ``f_step=(t_s, new_f)`` changes the frequency at t_s (phase continuous)."""
    t = np.arange(n) / fs; th = np.zeros(n); f = np.full(n, f_hz)
    if f_step:
        f[t >= f_step[0]] = f_step[1]
    th = phase_rad + 2 * np.pi * np.cumsum(f) / fs
    return amp * np.stack([np.sin(th), np.sin(th - 2 * np.pi / 3), np.sin(th + 2 * np.pi / 3)], axis=1)


@dataclass
class SyncWindow:
    dv_pu: float = 0.05
    df_hz: float = 0.067
    dphi_deg: float = 10.0
    t_close_s: float = 0.08


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def sync_check(dv_pu: float, df_hz: float, dphi_deg: float, w: SyncWindow | None = None) -> tuple[bool, str]:
    w = w or SyncWindow()
    pred = wrap_deg(dphi_deg + 360.0 * df_hz * w.t_close_s)
    if abs(dv_pu) > w.dv_pu:
        return False, "voltage difference"
    if abs(df_hz) > w.df_hz:
        return False, "slip frequency"
    if abs(pred) > w.dphi_deg:
        return False, "predicted angle at close"
    return True, "ok"


def inrush_pu(dphi_deg: float, dv_pu: float = 0.0, x_tie_pu: float = 0.1) -> float:
    return math.hypot(2 * math.sin(math.radians(dphi_deg) / 2), dv_pu) / x_tie_pu


def resync(f_island0: float = 49.70, f_grid: float = 50.02, dphi0_deg: float = 120.0, dv_pu: float = 0.03, dt: float = 0.01, t_end: float = 60.0,
           kp: float = 0.012, ki: float = 0.0008, df_limit_hz_s: float = 0.5, w: SyncWindow | None = None) -> dict:
    """Slip-control. State: island frequency f and the angle difference phi (island - grid). Controller sets the island frequency set-point; the island follows it with first-order lag
    (tau 0.3 s) and a rate limit. Closes when ``sync_check`` passes. Returns the trajectory and the closing angle."""
    w = w or SyncWindow(); f = f_island0; phi = dphi0_deg; integ = 0.0; traj = []
    n = int(t_end / dt); closed_at = None
    for i in range(n):
        t = i * dt
        err = -wrap_deg(phi)                                   # want phi -> 0
        integ += ki * err * dt
        f_set = f_grid + kp * err + integ
        f_set = min(max(f_set, f_grid - 0.5), f_grid + 0.5)
        df = (f_set - f) / 0.3
        df = min(max(df, -df_limit_hz_s), df_limit_hz_s)
        f += df * dt
        phi = wrap_deg(phi + 360.0 * (f - f_grid) * dt)
        traj.append((t, f, phi))
        ok, why = sync_check(dv_pu, f - f_grid, phi, w)
        if ok and closed_at is None:
            closed_at = t; break
    out = {"closed": closed_at is not None, "t_close_s": closed_at, "f_island_hz": f, "dphi_deg": phi, "trajectory": traj}
    out["inrush_pu"] = inrush_pu(phi, dv_pu)
    out["inrush_if_closed_at_start_pu"] = inrush_pu(dphi0_deg, dv_pu)
    return out
