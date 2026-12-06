"""Weather-normalised consumption anomaly (design note: 42 C but billed consumption drops).

Model per area: daily consumption = a + b*CDD + c*HDD + weekday effects, fitted on a reference window by least squares; residuals are standardised with
a robust scale (MAD). A sustained negative residual (one-sided CUSUM) while the weather says consumption should be HIGH is flagged as a billing/theft
anomaly. It cannot tell theft from a legitimate cause (an outage, a holiday, a factory closing, rooftop solar): the output is a ranked inspection list with
the weather-expected value attached, and outages in the feeder log are subtracted first when supplied.
"""
from __future__ import annotations

import numpy as np


def design(temp_c: np.ndarray, weekday: np.ndarray, base_c: float = 24.0) -> np.ndarray:
    cdd = np.maximum(temp_c - base_c, 0.0); hdd = np.maximum(18.0 - temp_c, 0.0)
    wd = np.stack([(weekday == d).astype(float) for d in range(1, 7)], axis=1)
    return np.column_stack([np.ones_like(temp_c), cdd, hdd, wd])


class ConsumptionModel:
    def fit(self, temp_c, weekday, kwh):
        X = design(np.asarray(temp_c, float), np.asarray(weekday))
        self.beta, *_ = np.linalg.lstsq(X, np.asarray(kwh, float), rcond=None)
        res = np.asarray(kwh, float) - X @ self.beta
        self.scale = float(np.median(np.abs(res - np.median(res))) * 1.4826 + 1e-9)
        return self

    def expected(self, temp_c, weekday):
        return design(np.asarray(temp_c, float), np.asarray(weekday)) @ self.beta

    def detect(self, temp_c, weekday, kwh, outage_days=None, k: float = 0.75, h: float = 8.0) -> dict:
        exp = self.expected(temp_c, weekday); z = (exp - np.asarray(kwh, float)) / self.scale          # positive when billed < expected
        if outage_days is not None:
            z = np.where(np.asarray(outage_days, bool), 0.0, z)
        s = 0.0; first = None; cus = np.zeros(len(z))
        for i, v in enumerate(z):
            s = max(0.0, s + v - k); cus[i] = s
            if first is None and s > h:
                first = i
        return {"first_alarm_day": first, "max_cusum": float(cus.max()), "mean_shortfall_pct": float(100.0 * np.mean((exp - np.asarray(kwh, float))[-30:] / exp[-30:]))}
