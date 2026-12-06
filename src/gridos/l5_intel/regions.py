"""Layer 5 — regional demand profiles (SYNTHETIC, shaped from public patterns).

These generate realistic-looking demand/temperature series for India, Nepal,
Europe and the Middle East so the whole stack can be demonstrated before real
SCADA/market data is attached. Replace `generate_load` with data loaders
(POSOCO/Grid-India, NEA, ENTSO-E Transparency, GCCIA) for production.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegionProfile:
    code: str
    name: str
    f_nom: float
    peak_mw: float
    min_ratio: float            # daily trough / peak
    temp_mean_c: float
    temp_annual_amp_c: float
    temp_daily_amp_c: float
    cooling_gain: float         # fractional load per +10C above 24C
    heating_gain: float         # fractional load per -10C below 15C
    daily_peaks: tuple          # ((hour, width_h, weight), ...)
    weekend_factor: float
    grid_ef_g_per_kwh: float    # average grid emission factor (illustrative)


REGIONS: dict[str, RegionProfile] = {
    "IN": RegionProfile("IN", "India", 50.0, 250_000, 0.70, 26.0, 8.0, 7.0, 0.22, 0.02,
                        ((13, 3.0, 0.55), (21, 2.5, 0.60)), 0.94, 700.0),
    "NP": RegionProfile("NP", "Nepal", 50.0, 2_800, 0.45, 17.0, 9.0, 6.0, 0.05, 0.18,
                        ((8, 1.8, 0.35), (19, 2.2, 0.85)), 0.92, 25.0),
    "EU": RegionProfile("EU", "Europe (continental)", 50.0, 380_000, 0.58, 11.0, 10.0, 4.0, 0.06, 0.12,
                        ((9, 2.5, 0.50), (19, 2.5, 0.55)), 0.86, 250.0),
    "ME": RegionProfile("ME", "Middle East (GCC)", 50.0, 110_000, 0.50, 33.0, 9.0, 8.0, 0.32, 0.0,
                        ((15, 3.5, 0.70), (21, 2.5, 0.50)), 0.97, 560.0),
    "KSA": RegionProfile("KSA", "Saudi Arabia (60 Hz)", 60.0, 62_000, 0.50, 33.0, 9.0, 8.0, 0.32, 0.0,
                         ((15, 3.5, 0.70), (21, 2.5, 0.50)), 0.97, 580.0),
}


def generate_load(profile: RegionProfile, hours: int, start_day: int = 0, seed: int = 0):
    """Return (hour_index, temperature_C, load_MW) arrays of length `hours`."""
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    day = start_day + t / 24.0
    hod = t % 24
    dow = (start_day + t // 24) % 7
    temp = (profile.temp_mean_c + profile.temp_annual_amp_c * np.cos(2 * np.pi * (day - 200) / 365.0)
            + profile.temp_daily_amp_c * np.cos(2 * np.pi * (hod - 15) / 24.0)
            + rng.normal(0, 1.2, hours))
    shape = np.zeros(hours)
    for h0, w, a in profile.daily_peaks:
        d = np.minimum(np.abs(hod - h0), 24 - np.abs(hod - h0))
        shape += a * np.exp(-0.5 * (d / w) ** 2)
    shape = shape / shape.max()
    base = profile.min_ratio + (1 - profile.min_ratio) * shape
    weather = (1 + profile.cooling_gain * np.maximum(temp - 24, 0) / 10
               + profile.heating_gain * np.maximum(15 - temp, 0) / 10)
    wk = np.where(dow >= 5, profile.weekend_factor, 1.0)
    load = base * weather * wk * (1 + rng.normal(0, 0.012, hours))
    load = load / load.max() * profile.peak_mw * 0.97
    return t, temp, load
