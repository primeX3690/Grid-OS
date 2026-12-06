"""Failure prediction for transformers and lines (design note: "which transformer or line will overload or fail").

Transformer: IEEE C57.91-style thermal model (top-oil rise with load ratio K, hot-spot rise with time constants, aging acceleration factor).
  ``Transformer.simulate`` steps the model on a load series; ``time_to_hotspot`` predicts when a load forecast crosses a hot-spot limit;
  ``CoolingFaultDetector`` flags a persistent positive residual between measured and modelled top-oil temperature (a failing cooler or
  a blocked radiator shows up as a bias, not as a spike).
Line: ``LineThermal`` uses ``l1_twin.dlr`` for the conductor temperature response and predicts the time at which a current forecast takes the
  conductor past its limit, under the ambient and wind that the forecast says.
``rank_risks`` merges both into one ordered list. Parameters are typical, the series in tests are synthetic: a utility fits the thermal
parameters from the nameplate/heat-run report and the detector threshold from its own history.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gridos.l1_twin.dlr import Conductor, heat_terms


@dataclass
class Transformer:
    name: str
    mva: float = 100.0
    d_to_r: float = 55.0          # rated top-oil rise over ambient, C
    d_h_r: float = 25.0           # rated hot-spot rise over top oil, C
    R: float = 3.2                # load loss / no-load loss at rated load
    n: float = 0.8                # oil exponent
    m: float = 0.8                # winding exponent
    tau_to_s: float = 3.0 * 3600  # top-oil time constant
    tau_w_s: float = 300.0        # winding time constant
    hot_limit_c: float = 120.0
    hot_alarm_c: float = 110.0

    def steady(self, k: float, ta: float):
        d_to = self.d_to_r * ((k * k * self.R + 1.0) / (self.R + 1.0)) ** self.n
        d_h = self.d_h_r * k ** (2.0 * self.m)
        return ta + d_to, ta + d_to + d_h

    def simulate(self, load_mva, ambient_c, dt_s: float = 60.0, t_to0: float | None = None):
        load = np.asarray(load_mva, float) / self.mva
        amb = np.broadcast_to(np.asarray(ambient_c, float), load.shape)
        to = np.zeros(len(load)); hs = np.zeros(len(load))
        cur_to = (self.steady(load[0], amb[0])[0] if t_to0 is None else t_to0); d_h = self.steady(load[0], amb[0])[1] - self.steady(load[0], amb[0])[0]
        for i, (k, ta) in enumerate(zip(load, amb)):
            to_u = self.steady(k, ta)[0]; dh_u = self.d_h_r * k ** (2.0 * self.m)
            cur_to += dt_s * (to_u - cur_to) / self.tau_to_s
            d_h += dt_s * (dh_u - d_h) / self.tau_w_s
            to[i], hs[i] = cur_to, cur_to + d_h
        return {"top_oil": to, "hot_spot": hs, "faa": self.aging_factor(hs)}

    @staticmethod
    def aging_factor(hs_c) -> np.ndarray:
        """F_AA = exp(15000/383 - 15000/(theta_H + 273)); 1.0 at 110 C (thermally upgraded paper)."""
        return np.exp(15000.0 / 383.0 - 15000.0 / (np.asarray(hs_c, float) + 273.0))

    def time_to_hotspot(self, state_to: float, state_dh: float, load_forecast_mva, ambient_forecast_c, dt_s: float = 60.0, limit: float | None = None):
        """Seconds until the predicted hot-spot exceeds ``limit`` (default hot_limit_c) under the forecast; None if it does not within it."""
        lim = self.hot_limit_c if limit is None else limit
        load = np.asarray(load_forecast_mva, float) / self.mva
        amb = np.broadcast_to(np.asarray(ambient_forecast_c, float), load.shape)
        to, d_h = state_to, state_dh
        for i, (k, ta) in enumerate(zip(load, amb)):
            to += dt_s * (self.steady(k, ta)[0] - to) / self.tau_to_s
            d_h += dt_s * (self.d_h_r * k ** (2 * self.m) - d_h) / self.tau_w_s
            if to + d_h > lim:
                return (i + 1) * dt_s
        return None


class CoolingFaultDetector:
    """One-sided CUSUM on (measured - modelled) top-oil temperature. ``k`` is the allowance and ``h`` the decision interval, in C."""

    def __init__(self, k: float = 1.0, h: float = 12.0):
        self.k, self.h, self.s = k, h, 0.0

    def update(self, measured: float, modelled: float) -> bool:
        self.s = max(0.0, self.s + (measured - modelled) - self.k)
        return self.s > self.h


@dataclass
class LineThermal:
    name: str
    conductor: Conductor = field(default_factory=Conductor)
    limit_c: float | None = None

    def time_to_limit(self, tc0: float, current_forecast_a, ambient_c, wind_ms, sun_wm2, dt_s: float = 30.0):
        lim = self.conductor.t_max_c if self.limit_c is None else self.limit_c
        tc = tc0; c = self.conductor
        I = np.asarray(current_forecast_a, float)
        amb = np.broadcast_to(np.asarray(ambient_c, float), I.shape); w = np.broadcast_to(np.asarray(wind_ms, float), I.shape)
        sun = np.broadcast_to(np.asarray(sun_wm2, float), I.shape)
        for i in range(len(I)):
            qc, qr, qs = heat_terms(c, tc, amb[i], w[i], sun[i])
            tc += dt_s * (I[i] ** 2 * c.r(tc) + qs - qc - qr) / c.heat_capacity_j_m_k
            if tc > lim:
                return (i + 1) * dt_s, tc
        return None, tc


def rank_risks(assets: list[dict]) -> list[dict]:
    """assets: [{name, kind, time_to_limit_s (None = safe in the horizon), margin_c}] -> ordered, most urgent first; None sorts last,
    among those by smallest margin."""
    big = 1e12
    return sorted(assets, key=lambda a: ((a["time_to_limit_s"] if a["time_to_limit_s"] is not None else big), a.get("margin_c", big)))
