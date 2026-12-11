"""Probabilistic multi-horizon forecasting (P10/P50/P90) for load and renewable output, plus a parametric dust-front ramp nowcast.

Horizons run from 15 minutes (intraday) to 48 hours (day-ahead). One quantile gradient-boosted model per (horizon, quantile),
trained on lagged values, calendar harmonics and (optionally) an NWP exogenous series; quantiles are sorted to forbid crossing and
can be conformally widened on a calibration window so the empirical P10-P90 coverage matches the nominal 80%.
Metrics: pinball loss, empirical coverage, interval width. No claim is made about accuracy on real plants (trained here on synthetic data).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

QUANTILES = (0.1, 0.5, 0.9)
DEFAULT_HORIZONS_MIN = (15, 60, 360, 1440, 2880)


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> float:
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(tau * d, (tau - 1.0) * d)))


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))


@dataclass
class ProbForecaster:
    step_min: int = 15
    horizons_min: tuple = DEFAULT_HORIZONS_MIN
    max_iter: int = 80
    models: dict = field(default_factory=dict)
    widen: dict = field(default_factory=dict)       # horizon -> (lo_shift, hi_shift) from conformal calibration

    def _lags(self, y: np.ndarray, t: np.ndarray):
        per_h, per_d = 60 // self.step_min, 24 * 60 // self.step_min
        cols = [y[t]] + [y[np.maximum(t - k, 0)] for k in (1, 2, 4, per_h * 2, per_d // 4, per_d // 2, per_d - 1, per_d)]
        return cols

    def _features(self, y, t, hod, exo, h_steps):
        cols = self._lags(y, t)
        tgt_hod = (hod[t] + h_steps * self.step_min / 60.0) % 24.0
        cols += [np.sin(2 * math.pi * tgt_hod / 24), np.cos(2 * math.pi * tgt_hod / 24), np.full(t.shape, float(h_steps))]
        if exo is not None:
            cols.append(exo[np.minimum(t + h_steps, len(exo) - 1)])      # NWP value valid at the target time
        return np.column_stack(cols)

    def fit(self, y: np.ndarray, hod: np.ndarray, exo: np.ndarray | None = None, calib_frac: float = 0.2) -> "ProbForecaster":
        y = np.asarray(y, float)
        per_d = 24 * 60 // self.step_min
        for hm in self.horizons_min:
            h = max(1, hm // self.step_min)
            idx = np.arange(per_d, len(y) - h)
            cut = int(len(idx) * (1 - calib_frac))
            tr, ca = idx[:cut], idx[cut:]
            X, Y = self._features(y, tr, hod, exo, h), y[tr + h]
            for q in QUANTILES:
                m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=self.max_iter, learning_rate=0.08, max_depth=5, random_state=7)
                self.models[(hm, q)] = m.fit(X, Y)
            lo, mid, hi = self._raw(y, ca, hod, exo, hm)
            yc = y[ca + h]
            n = len(yc)
            k = lambda a: min(n - 1, max(0, int(math.ceil((n + 1) * a)) - 1))
            self.widen[hm] = (float(max(0.0, np.sort(lo - yc)[k(0.9)])), float(max(0.0, np.sort(yc - hi)[k(0.9)])))   # conformal (CQR-style) shifts
        return self

    def _raw(self, y, t, hod, exo, hm):
        h = max(1, hm // self.step_min)
        X = self._features(y, t, hod, exo, h)
        p = np.sort(np.column_stack([self.models[(hm, q)].predict(X) for q in QUANTILES]), axis=1)    # forbid crossing
        return p[:, 0], p[:, 1], p[:, 2]

    def predict(self, y, t, hod, exo, horizon_min: int, floor: float = 0.0, cap: float | None = None) -> dict:
        lo, mid, hi = self._raw(np.asarray(y, float), np.asarray(t), hod, exo, horizon_min)
        a, b = self.widen.get(horizon_min, (0.0, 0.0))
        lo, hi = lo - a, hi + b
        lo, mid, hi = (np.clip(v, floor, cap) for v in (lo, mid, hi))
        return {"p10": lo, "p50": mid, "p90": hi}


def evaluate(fc: ProbForecaster, y, hod, exo, test_slice: slice) -> dict:
    out = {}
    t_all = np.arange(len(y))
    for hm in fc.horizons_min:
        h = max(1, hm // fc.step_min)
        t = t_all[test_slice]
        t = t[t + h < len(y)]
        p = fc.predict(y, t, hod, exo, hm)
        yt = np.asarray(y)[t + h]
        out[hm] = {"coverage_80": coverage(yt, p["p10"], p["p90"]), "pinball_p50": pinball(yt, p["p50"], 0.5), "width": float(np.mean(p["p90"] - p["p10"]))}
    return out


# ---------------------------------------------------------------- MENA dust / sandstorm front
def dust_front_ramp(clear_sky_ghi: np.ndarray, step_min: int, front_distance_km: float, front_speed_ms: float, aod_peak: float,
                    front_width_km: float = 15.0, now_idx: int = 0, k_ext: float = 0.45) -> dict:
    """Parametric nowcast of the GHI ramp a haboob/dust front causes at a plant.

    Inputs come from satellite/radar/AOD observation of the front (distance, speed) - this is a transport + Beer-Lambert model,
    not a numerical weather prediction. Direct beam is attenuated as exp(-k*AOD*m) with air mass m=1/cos(z) approximated by
    1/max(ghi/1000, 0.15); the ramp rises linearly over the front width, then holds at ``aod_peak``.
    Returns the attenuated GHI path, arrival time, minimum multiplier and the worst 15-min ramp rate (fraction of clear-sky).
    """
    g = np.asarray(clear_sky_ghi, float)
    n = len(g)
    t_s = (np.arange(n) - now_idx) * step_min * 60.0
    arrive_s = front_distance_km * 1000.0 / max(front_speed_ms, 0.1)
    ramp_s = front_width_km * 1000.0 / max(front_speed_ms, 0.1)
    frac = np.clip((t_s - arrive_s) / max(ramp_s, 1.0), 0.0, 1.0)
    aod = aod_peak * frac
    air_mass = 1.0 / np.maximum(g / 1000.0, 0.15)
    mult = np.exp(-k_ext * aod * np.minimum(air_mass, 6.0))
    out = g * mult
    per = max(1, 15 // step_min)
    d = np.abs(np.diff(mult[::per])) if n > per else np.zeros(1)
    return {"ghi": out, "multiplier": mult, "arrival_min": arrive_s / 60.0, "min_multiplier": float(mult.min()), "max_ramp_15min": float(d.max()) if d.size else 0.0}
