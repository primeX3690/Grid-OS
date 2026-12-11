"""Monte-Carlo frequency turbulence on a multi-area grid with mixed synchronous machines (kinetic inertia), grid-forming inverters (virtual inertia, power-limited) and
grid-following inverters (zero inertia). Sub-second (10 ms) steps resolve the micro-fluctuations that load noise and wind/solar variability cause when inertia is low.

Per area i:  2 H_i S_i d(w_i)/dt = dP_i(t) - D_i S_i w_i - sum_j T_ij (th_i - th_j) + P_primary_i ,  d(th_i)/dt = w_i * 2 pi f0,
with H_i = H_sg s_sg + H_gfm s_gfm (GFL contributes none) and dP_i = OU load noise + OU RES noise scaled by the inverter share. Frequency is f0 (1 + w), f0 from the ACTIVE region
(``nominal.nominal_frequency``), so the same code serves 50 and 60 Hz systems. All runs are vectorised over the Monte-Carlo dimension.
This is an aggregate (centre-of-inertia per area) model: it says nothing about local oscillation modes or protection behaviour inside an area."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gridos.nominal import nominal_frequency


@dataclass
class AreaMix:
    s_mva: float = 10_000.0
    sg_share: float = 0.6
    gfm_share: float = 0.1                 # remainder is grid-following (zero inertia)
    h_sg_s: float = 5.0
    h_gfm_s: float = 3.0                   # virtual inertia constant of the grid-forming fleet (on its own rating)
    damping_pu: float = 1.0                # load damping, MW/MW per unit frequency deviation
    droop: float = 0.05
    primary_share: float = 0.5             # fraction of the area able to provide governor response
    load_noise_pu: float = 0.004           # std of load fluctuation (pu of area MVA, 1 s correlation)
    res_noise_pu: float = 0.02             # std of RES fluctuation at 100 % inverter share
    tau_load_s: float = 1.0
    tau_res_s: float = 3.0

    @property
    def ibr_share(self) -> float:
        return max(0.0, 1.0 - self.sg_share)

    @property
    def h_eq_s(self) -> float:
        return self.h_sg_s * self.sg_share + self.h_gfm_s * self.gfm_share


def simulate(areas: list[AreaMix], tie_mw_per_rad: float = 3000.0, tie_damping_mw_per_pu: float = 40_000.0, runs: int = 200, t_end_s: float = 60.0, dt: float = 0.01, seed: int = 0, f0: float | None = None,
             rocof_window_s: float = 0.5, band_hz: float = 0.2) -> dict:
    f0 = nominal_frequency() if f0 is None else f0
    rng = np.random.default_rng(seed)
    A, n = len(areas), int(round(t_end_s / dt))
    S = np.array([a.s_mva for a in areas])
    H2 = np.maximum(2.0 * np.array([a.h_eq_s for a in areas]) * S, 1e-6)
    D = np.array([a.damping_pu for a in areas]) * S
    prim = np.array([a.primary_share * a.sg_share / a.droop for a in areas]) * S          # MW per unit frequency deviation (only synchronous plant has governors)
    sl, sr = np.array([a.load_noise_pu for a in areas]) * S, np.array([a.res_noise_pu * a.ibr_share for a in areas]) * S
    al, ar = np.exp(-dt / np.array([a.tau_load_s for a in areas])), np.exp(-dt / np.array([a.tau_res_s for a in areas]))
    w = np.zeros((runs, A)); th = np.zeros((runs, A)); pl = np.zeros((runs, A)); pr = np.zeros((runs, A)); gov = np.zeros((runs, A))
    w_hist = np.empty((n, runs, A), dtype=np.float32)
    T = tie_mw_per_rad
    for k in range(n):
        pl = al * pl + np.sqrt(1 - al ** 2) * sl * rng.standard_normal((runs, A))
        pr = ar * pr + np.sqrt(1 - ar ** 2) * sr * rng.standard_normal((runs, A))
        dP = -(pl + pr)
        tie = np.zeros((runs, A))
        if A > 1:
            lap = (lambda x: 2 * x - np.roll(x, 1, axis=1) - np.roll(x, -1, axis=1)) if A > 2 else (lambda x: x - x[:, ::-1])
            tie = T * lap(th) + tie_damping_mw_per_pu * lap(w)          # synchronising torque + inter-area damping (PSS / HVDC modulation equivalent)
        gov += dt / 0.5 * (-prim * w - gov)                          # first-order primary response (0.5 s)
        dw = (dP - D * w - tie + gov) / H2
        w += dt * dw
        th += dt * w * 2 * np.pi * f0
        w_hist[k] = w
    df = w_hist * f0
    nw = max(int(round(rocof_window_s / dt)), 1)
    rocof = np.abs(df[nw:] - df[:-nw]) / rocof_window_s
    return {"f0": f0, "std_hz": float(df.std()), "max_dev_hz": float(np.abs(df).max()), "p999_dev_hz": float(np.quantile(np.abs(df), 0.999)),
            "rocof_p99_hz_s": float(np.quantile(rocof, 0.99)), "rocof_max_hz_s": float(rocof.max()), "prob_outside_band": float(np.mean(np.abs(df).max(axis=(0, 2)) > band_hz)),
            "per_area_std_hz": df.std(axis=(0, 1)).tolist(), "h_eq_s": [a.h_eq_s for a in areas], "ibr_share": [a.ibr_share for a in areas], "runs": runs, "dt": dt}
