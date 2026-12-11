"""Layer 5 — forecasting engine extensions: weather + festival calendar, 24 h and 7-day horizons, renewable output.

* ``FestivalCalendar``  user-supplied event days (CSV or list).  No festival dates are built in: many follow lunar or
  regional calendars that change every year, so the operator supplies them.  ``demo_events`` makes synthetic ones.
* ``HorizonForecaster`` direct multi-horizon gradient-boosting forecaster.  For horizon H the lag features are >= H, so
  nothing from the future leaks in; weather enters as the *forecast* temperature (supplied by the caller) and festival
  features (is-event, days-to-event, days-since-event).
* ``pv_power`` / ``wind_power``  physical conversion of irradiance / wind-speed forecasts to MW.
* ``RenewableForecast``  turns weather forecast arrays into solar/wind output with a simple error band.

LSTM and Prophet remain available through ``forecast.get_model`` when installed; this module uses scikit-learn only.
"""
from __future__ import annotations

import csv
import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .regions import RegionProfile, generate_load


# ----------------------------------------------------------------------------- festival calendar
@dataclass
class FestivalCalendar:
    days: dict = field(default_factory=dict)        # day index -> name

    @classmethod
    def from_csv(cls, path: str, start: dt.date, region: str | None = None, min_confidence: str = "tentative") -> "FestivalCalendar":
        """CSV columns: date (YYYY-MM-DD), name; optional region (``IN;NP`` style list) and confidence
        (fixed > sourced > approximate > tentative).  ``region`` keeps only rows that name it (or have no region column)."""
        rank = {"fixed": 3, "sourced": 2, "approximate": 1, "tentative": 0}
        out = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if region and row.get("region") and region not in row["region"].split(";"):
                    continue
                if rank.get((row.get("confidence") or "fixed").strip(), 3) < rank[min_confidence]:
                    continue
                d = dt.date.fromisoformat(row["date"].strip())
                out[(d - start).days] = row.get("name", "event").strip()
        return cls(out)

    @classmethod
    def from_dates(cls, dates: list, start: dt.date) -> "FestivalCalendar":
        return cls({(d - start).days: n for d, n in dates})

    def flags(self, hours: np.ndarray, horizon_days: int = 3) -> np.ndarray:
        day = (hours // 24).astype(int)
        ev = np.array(sorted(self.days)) if self.days else np.array([], dtype=int)
        is_ev = np.isin(day, ev).astype(float)
        if len(ev) == 0:
            return np.column_stack([is_ev, np.full(len(day), float(horizon_days)), np.full(len(day), float(horizon_days))])
        to_next = np.array([ (ev[ev >= d].min() - d) if (ev >= d).any() else horizon_days for d in day], float)
        since = np.array([ (d - ev[ev <= d].max()) if (ev <= d).any() else horizon_days for d in day], float)
        return np.column_stack([is_ev, np.minimum(to_next, horizon_days), np.minimum(since, horizon_days)])


def demo_events(n_days: int, every: int = 37, offset: int = 11) -> dict:
    return {d: "synthetic-event" for d in range(offset, n_days, every)}


def load_with_events(profile: RegionProfile, hours: int, events: dict, factor: float = 0.82, seed: int = 0):
    """Synthetic demand where event days run at ``factor`` of normal and the following day recovers at 0.96."""
    t, temp, load = generate_load(profile, hours, seed=seed)
    day = t // 24
    f = np.ones(hours)
    for d in events:
        f[day == d] = factor
        f[day == d + 1] = 0.96
    return t, temp, load * f


# ----------------------------------------------------------------------------- multi-horizon forecaster
@dataclass
class HorizonForecaster:
    horizon_h: int = 24
    use_festival: bool = True
    seed: int = 0

    def _lags(self) -> tuple:
        h = self.horizon_h
        base = {h, h + 24, 168 if h <= 168 else h}
        return tuple(sorted(base))

    def _X(self, hours, temp_fc, load, cal: FestivalCalendar | None):
        hod, dow, doy = hours % 24, (hours // 24) % 7, (hours / 24.0) % 365
        cols = [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24), dow,
                np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365), temp_fc]
        if self.use_festival and cal is not None:
            cols += list(cal.flags(hours).T)
        for L in self._lags():
            lagged = np.full(len(load), np.nan)
            lagged[L:] = load[:-L]
            cols.append(lagged)
        return np.column_stack(cols)

    def fit(self, hours, temp_fc, load, cal: FestivalCalendar | None = None) -> "HorizonForecaster":
        X = self._X(hours, temp_fc, load, cal)
        ok = ~np.isnan(X).any(axis=1)
        self.m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.07, max_depth=6, random_state=self.seed)
        self.m.fit(X[ok], load[ok])
        return self

    def predict(self, hours, temp_fc, load, cal: FestivalCalendar | None = None) -> np.ndarray:
        X = self._X(hours, temp_fc, load, cal)
        out = np.full(len(hours), np.nan)
        ok = ~np.isnan(X).any(axis=1)
        out[ok] = self.m.predict(X[ok])
        return out


def mape(y, yhat) -> float:
    ok = ~np.isnan(yhat)
    return float(np.mean(np.abs((y[ok] - yhat[ok]) / y[ok])) * 100)


def evaluate_horizons(profile: RegionProfile, horizons=(24, 168), train_days: int = 420, test_days: int = 60,
                      events: dict | None = None, temp_err_c: float = 1.0, seed: int = 1) -> dict:
    """MAPE per horizon with and without festival features; temperature is a *forecast* (actual + error)."""
    hours = (train_days + test_days) * 24
    events = events if events is not None else demo_events(train_days + test_days)
    t, temp, load = load_with_events(profile, hours, events, seed=seed)
    rng = np.random.default_rng(seed + 5)
    temp_fc = temp + rng.normal(0, temp_err_c, hours)
    cal = FestivalCalendar({d: n for d, n in events.items()})
    split = train_days * 24
    res: dict = {}
    ev_mask = np.isin(t[split:] // 24, list(events))
    for h in horizons:
        row = {}
        for use in (False, True):
            m = HorizonForecaster(h, use).fit(t[:split], temp_fc[:split], load[:split], cal)
            pred = m.predict(t, temp_fc, load, cal)[split:]
            row["with_festival" if use else "no_festival"] = {
                "mape": mape(load[split:], pred),
                "mape_event_days": mape(load[split:][ev_mask], pred[ev_mask]) if ev_mask.any() else float("nan")}
        res[h] = row
    return res


# ----------------------------------------------------------------------------- weather -> renewable power
def pv_power(irradiance_wm2, temp_c, capacity_mw: float, temp_coeff: float = -0.004, noct_rise_c: float = 25.0,
             derate: float = 0.86):
    """Plane-of-array irradiance -> AC MW.  cell temp = ambient + rise * G/800; power ~ G/1000 * (1 + k (Tc-25))."""
    g = np.maximum(np.asarray(irradiance_wm2, float), 0.0)
    tc = np.asarray(temp_c, float) + noct_rise_c * g / 800.0
    p = capacity_mw * derate * g / 1000.0 * (1.0 + temp_coeff * (tc - 25.0))
    return np.clip(p, 0.0, capacity_mw)


def wind_power(wind_ms, capacity_mw: float, cut_in: float = 3.0, rated: float = 12.0, cut_out: float = 25.0):
    """Cubic ramp between cut-in and rated, flat to cut-out, zero beyond (storm shutdown)."""
    v = np.asarray(wind_ms, float)
    frac = np.where(v < cut_in, 0.0, np.where(v < rated, (v ** 3 - cut_in ** 3) / (rated ** 3 - cut_in ** 3),
                                              np.where(v < cut_out, 1.0, 0.0)))
    return capacity_mw * frac


@dataclass
class RenewableForecast:
    solar_mw: float
    wind_mw: float
    ghi_error_frac: float = 0.15
    wind_error_ms: float = 1.2

    def forecast(self, ghi_wm2, temp_c, wind_ms) -> dict:
        solar = pv_power(ghi_wm2, temp_c, self.solar_mw)
        wind = wind_power(wind_ms, self.wind_mw)
        lo_s = pv_power(np.asarray(ghi_wm2) * (1 - self.ghi_error_frac), temp_c, self.solar_mw)
        hi_s = pv_power(np.asarray(ghi_wm2) * (1 + self.ghi_error_frac), temp_c, self.solar_mw)
        lo_w = wind_power(np.maximum(np.asarray(wind_ms) - self.wind_error_ms, 0), self.wind_mw)
        hi_w = wind_power(np.asarray(wind_ms) + self.wind_error_ms, self.wind_mw)
        return {"solar": solar, "wind": wind, "total": solar + wind, "low": lo_s + lo_w, "high": hi_s + hi_w}


def solar_position(doy, hour_local, lat_deg: float = 26.0, lon_deg: float = 82.0, tz_h: float = 5.5):
    """Cosine of the solar zenith angle.  Declination from Spencer's series, equation of time from the same series, hour angle from
    local clock time, longitude and time-zone offset (defaults: eastern UP / Bihar, IST)."""
    doy = np.asarray(doy, float); hl = np.asarray(hour_local, float)
    g = 2 * np.pi * (doy - 1) / 365.0
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot_min = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    solar_time = hl + (lon_deg - 15.0 * tz_h) / 15.0 + eot_min / 60.0
    omega = np.radians(15.0 * (solar_time - 12.0))
    lat = np.radians(lat_deg)
    return np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(omega)


def clear_sky_ghi(hours: np.ndarray, lat_deg: float = 26.0, peak: float = 1000.0, cloud: np.ndarray | None = None,
                  lon_deg: float = 82.0, tz_h: float = 5.5, start_doy: int = 1) -> np.ndarray:
    """Haurwitz clear-sky global horizontal irradiance, GHI = 1098 cos(z) exp(-0.057 / cos(z)) W/m2, from the solar position at each
    hour index (hour 0 = midnight of day ``start_doy``).  ``cloud`` in [0, 1] attenuates it (Kasten-Czeplak: 1 - 0.75 c^3.4).
    ``peak`` rescales (1000 = unchanged)."""
    hours = np.asarray(hours)
    doy = start_doy + hours // 24
    cz = solar_position(doy, hours % 24 + 0.5, lat_deg, lon_deg, tz_h)           # mid-hour
    g = np.where(cz > 0.0, 1098.0 * cz * np.exp(-0.057 / np.maximum(cz, 1e-6)), 0.0) * (peak / 1000.0)
    if cloud is not None:
        g = g * (1.0 - 0.75 * np.asarray(cloud) ** 3.4)
    return g


def synthetic_weather(hours: int, lat_deg: float = 26.0, start_doy: int = 1, seed: int = 0) -> dict:
    """GENERATED weather (not measurements): cloud index = AR(1) with a monsoon (Jun-Sep) bias, temperature = seasonal + diurnal + noise,
    wind = AR(1) Gaussian mapped to a Weibull(shape 2, scale 5.5 m/s) marginal with an afternoon boost.  Physically plausible inputs for
    the conversion and forecasting code; use a weather service's forecast/reanalysis for real work."""
    from scipy.stats import norm, weibull_min
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    doy = start_doy + t // 24
    monsoon = np.exp(-0.5 * ((doy - 200) / 40.0) ** 2)
    mean_c = 0.15 + 0.45 * monsoon
    a = np.zeros(hours); x = 0.0
    for i in range(hours):
        x = 0.96 * x + math.sqrt(1 - 0.96 ** 2) * rng.normal()
        a[i] = x
    cloud = np.clip(mean_c + 0.28 * a, 0.0, 1.0)
    temp = 25.0 + 8.0 * np.cos(2 * np.pi * (doy - 150) / 365.0) + 6.0 * np.cos(2 * np.pi * ((t % 24) - 15) / 24.0) - 4.0 * cloud + rng.normal(0, 0.8, hours)
    w = np.zeros(hours); y = 0.0
    for i in range(hours):
        y = 0.93 * y + math.sqrt(1 - 0.93 ** 2) * rng.normal()
        w[i] = y
    wind = weibull_min.ppf(norm.cdf(w), 2.0, scale=5.5) * (1.0 + 0.25 * np.exp(-0.5 * (((t % 24) - 15) / 4.0) ** 2))
    return {"cloud": cloud, "temp_c": temp, "wind_ms": wind, "ghi": clear_sky_ghi(t, lat_deg, 1000.0, cloud, start_doy=start_doy)}


# ----------------------------------------------------------------------------- Prophet-style additive model (numpy, no extra dependency)
@dataclass
class AdditiveForecaster:
    """log(load) = piecewise-linear trend + Fourier seasonalities (daily/weekly/yearly) + event effects + temperature hinges, fitted by ridge.
    Same structure as Prophet (trend with changepoints + Fourier seasonality + holiday regressors), implemented directly so it runs without the
    prophet package; it is not the Prophet library.  No lag features, so any horizon works with just future weather/events."""
    n_changepoints: int = 8
    daily_k: int = 8
    weekly_k: int = 3
    yearly_k: int = 6
    event_window: int = 1
    ridge: float = 1e-3
    use_festival: bool = True

    def _X(self, hours, temp, cal):
        t = np.asarray(hours, float)
        cols = [np.ones_like(t), t / 8760.0]
        for c in np.linspace(0.1, 0.9, self.n_changepoints) * self._span:
            cols.append(np.maximum(t - c, 0.0) / 8760.0)
        for k in range(1, self.daily_k + 1):
            cols += [np.sin(2 * np.pi * k * t / 24), np.cos(2 * np.pi * k * t / 24)]
        for k in range(1, self.weekly_k + 1):
            cols += [np.sin(2 * np.pi * k * t / 168), np.cos(2 * np.pi * k * t / 168)]
        for k in range(1, self.yearly_k + 1):
            cols += [np.sin(2 * np.pi * k * t / 8766), np.cos(2 * np.pi * k * t / 8766)]
        cols += [np.maximum(temp - 24.0, 0.0) / 10, np.maximum(15.0 - temp, 0.0) / 10]
        if self.use_festival and cal is not None:
            day = (t // 24).astype(int)
            ev = np.array(sorted(cal.days)) if cal.days else np.array([], dtype=int)
            for off in range(-self.event_window, self.event_window + 1):
                cols.append(np.isin(day, ev + off).astype(float))
        return np.column_stack(cols)

    def fit(self, hours, temp, load, cal: FestivalCalendar | None = None) -> "AdditiveForecaster":
        self._span = float(np.max(hours))
        X = self._X(hours, temp, cal)
        y = np.log(load)
        A = X.T @ X + self.ridge * np.eye(X.shape[1])
        self.w = np.linalg.solve(A, X.T @ y)
        return self

    def predict(self, hours, temp, cal: FestivalCalendar | None = None) -> np.ndarray:
        return np.exp(self._X(hours, temp, cal) @ self.w)


def dust_front_ramp(*args, **kwargs):
    """MENA pack: dust/sandstorm front -> GHI ramp nowcast (implementation in ``forecast_prob.dust_front_ramp``)."""
    from .forecast_prob import dust_front_ramp as _f
    return _f(*args, **kwargs)
