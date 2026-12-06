"""Layer 5 — demand forecasting with a pluggable model registry.

CPU-first: seasonal-naive baseline + HistGradientBoosting (scikit-learn).
Heavier models (XGBoost / Prophet / LSTM) are loaded lazily via the registry
when installed (`pip install gridos[ml]`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .regions import RegionProfile, generate_load

LAGS = (24, 48, 168)       # day-ahead safe lags (>=24h)


def features(hours: np.ndarray, temp: np.ndarray, load: np.ndarray | None, lags=LAGS) -> np.ndarray:
    hod, dow, doy = hours % 24, (hours // 24) % 7, (hours / 24.0) % 365
    cols = [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24), dow,
            np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365), temp]
    if load is not None:
        for L in lags:
            lagged = np.full_like(load, np.nan, dtype=float)
            lagged[L:] = load[:-L]
            cols.append(lagged)
    return np.column_stack(cols)


def mape(y, yhat) -> float:
    return float(np.mean(np.abs((y - yhat) / y)) * 100)


class SeasonalNaive:
    name = "seasonal_naive"

    def fit(self, X, y): return self

    def predict_series(self, load: np.ndarray) -> np.ndarray:
        out = np.full_like(load, np.nan, dtype=float)
        out[168:] = load[:-168]
        return out


class GBModel:
    name = "hgb"

    def __init__(self, **kw):
        self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_depth=6, **kw)

    def fit(self, X, y):
        ok = ~np.isnan(X).any(axis=1)
        self.m.fit(X[ok], y[ok]); return self

    def predict(self, X): return self.m.predict(X)


class XGBModel(GBModel):
    name = "xgboost"

    def __init__(self):
        try:
            import xgboost as xgb  # type: ignore
        except ImportError as e:
            raise RuntimeError("pip install gridos[ml] for xgboost") from e
        self.m = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, n_jobs=2, tree_method="hist")


class ProphetModel:
    """Prophet with temperature regressor. Works on (hours, temp, load) series, not the lag matrix."""
    name = "prophet"

    def fit_series(self, hours, temp, load):
        import logging
        import pandas as pd
        from prophet import Prophet  # type: ignore
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        logging.getLogger("prophet").setLevel(logging.ERROR)
        self.base = pd.Timestamp("2024-01-01")
        df = pd.DataFrame({"ds": self.base + pd.to_timedelta(hours, unit="h"), "y": load, "temp": temp})
        self.m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
        self.m.add_regressor("temp")
        self.m.fit(df)
        return self

    def predict_series(self, hours, temp):
        import pandas as pd
        df = pd.DataFrame({"ds": self.base + pd.to_timedelta(hours, unit="h"), "temp": temp})
        return self.m.predict(df)["yhat"].to_numpy()


class LSTMModel:
    """PyTorch LSTM (CPU). Input: 48 h of [load, temp, sin, cos] ending 24 h before target + known covariates at target.
    Requires `pip install torch` (CPU is fine). Executed and tested (tests/test_forecast_models.py); on the bundled synthetic
    regional data it beats seasonal-naive for IN but not for EU (see README) — tune window/epochs on real data."""
    name = "lstm"
    WIN, GAP = 48, 24

    def __init__(self, hidden: int = 64, epochs: int = 40, lr: float = 3e-3, seed: int = 0):
        try:
            import torch  # type: ignore
        except ImportError as e:
            raise RuntimeError("LSTM needs `pip install torch` (CPU build is fine)") from e
        self.torch, self.hidden, self.epochs, self.lr, self.seed = torch, hidden, epochs, lr, seed

    def _windows(self, hours, temp, load, idx):
        t = self.torch
        sin, cos = np.sin(2 * np.pi * (hours % 24) / 24), np.cos(2 * np.pi * (hours % 24) / 24)
        seq = np.stack([(load - self.mu) / self.sd, (temp - self.tmu) / self.tsd, sin, cos], axis=1).astype(np.float32)
        X = np.stack([seq[i - self.GAP - self.WIN + 1: i - self.GAP + 1] for i in idx])
        C = np.stack([seq[i, 1:] for i in idx])
        return t.from_numpy(X), t.from_numpy(C)

    def fit_series(self, hours, temp, load):
        t, nn = self.torch, self.torch.nn
        t.manual_seed(self.seed)
        self.mu, self.sd, self.tmu, self.tsd = load.mean(), load.std(), temp.mean(), temp.std()
        idx = np.arange(self.GAP + self.WIN, len(load))
        X, C = self._windows(hours, temp, load, idx)
        y = t.from_numpy(((load[idx] - self.mu) / self.sd).astype(np.float32))

        class Net(nn.Module):
            def __init__(s, h):
                super().__init__(); s.l = nn.LSTM(4, h, batch_first=True); s.o = nn.Sequential(nn.Linear(h + 3, 32), nn.ReLU(), nn.Linear(32, 1))
            def forward(s, x, c):
                out, _ = s.l(x); return s.o(t.cat([out[:, -1], c], dim=1)).squeeze(-1)
        self.net = Net(self.hidden)
        opt = t.optim.Adam(self.net.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            perm = t.randperm(len(y))
            for b in range(0, len(y), 256):
                j = perm[b:b + 256]
                opt.zero_grad(); loss = nn.functional.mse_loss(self.net(X[j], C[j]), y[j]); loss.backward(); opt.step()
        return self

    def predict_series(self, hours, temp, load, idx):
        X, C = self._windows(hours, temp, load, idx)
        with self.torch.no_grad():
            return self.net(X, C).numpy() * self.sd + self.mu


def get_model(name: str):
    if name == "hgb":
        return GBModel()
    if name == "naive":
        return SeasonalNaive()
    if name == "xgboost":
        return XGBModel()
    if name == "prophet":
        return ProphetModel()
    if name == "lstm":
        return LSTMModel()
    raise ValueError(f"unknown model '{name}'")


@dataclass
class ForecastReport:
    region: str
    mape_model: float
    mape_naive: float
    peak_error_pct: float


def evaluate_region(profile: RegionProfile, train_days: int = 540, test_days: int = 60, seed: int = 1) -> ForecastReport:
    hours = (train_days + test_days) * 24
    t, temp, load = generate_load(profile, hours, seed=seed)
    X = features(t, temp, load)
    split = train_days * 24
    model = GBModel().fit(X[:split], load[:split])
    ok = ~np.isnan(X[split:]).any(axis=1)
    pred = model.predict(X[split:][ok]); y = load[split:][ok]
    naive = SeasonalNaive().predict_series(load)[split:][ok]
    peak_err = abs(pred.max() - y.max()) / y.max() * 100
    return ForecastReport(profile.code, mape(y, pred), mape(y, naive), float(peak_err))


def shortfall_risk(forecast_mw: np.ndarray, available_mw: float) -> dict:
    gap = np.maximum(forecast_mw - available_mw, 0)
    return {"hours_at_risk": int((gap > 0).sum()), "unserved_mwh": float(gap.sum()), "peak_gap_mw": float(gap.max())}


def evaluate_models(profile: RegionProfile, models=("naive", "hgb", "xgboost", "prophet"),
                    train_days: int = 540, test_days: int = 60, seed: int = 1) -> dict:
    """Day-ahead MAPE (%) per model on a region's synthetic series; unavailable models are reported, not hidden."""
    hours = (train_days + test_days) * 24
    t, temp, load = generate_load(profile, hours, seed=seed)
    split = train_days * 24
    X = features(t, temp, load)
    ok = ~np.isnan(X[split:]).any(axis=1)
    y = load[split:][ok]
    out: dict = {}
    for name in models:
        try:
            m = get_model(name)
            if name == "naive":
                pred = m.predict_series(load)[split:][ok]
            elif name == "prophet":
                m.fit_series(t[:split], temp[:split], load[:split])
                pred = m.predict_series(t[split:], temp[split:])[ok]
            elif name == "lstm":
                m.fit_series(t[:split], temp[:split], load[:split])
                idx = np.arange(split, hours)[ok]
                pred = m.predict_series(t, temp, load, idx)
            else:
                m.fit(X[:split], load[:split]); pred = m.predict(X[split:][ok])
            out[name] = round(mape(y, pred), 3)
        except RuntimeError as e:
            out[name] = f"unavailable: {e}"
    return out
