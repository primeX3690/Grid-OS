"""Real-time Dynamic Line Rating: IEEE Std 738-2012 and CIGRE TB 601 heat balances, sag/clearance limit, and fusion of
hyper-local weather with PMU/SCADA current into a dynamic ampacity and congestion alert.

Scope / honesty: heat balance equations are the published steady-state forms; the CIGRE convection uses the TB 207/601 Nusselt
correlations (forced with wind-angle factor, natural, max of the two). Sag uses a *thermal-elongation-only* parabolic model
(no elastic stretch, creep or ice/wind load): good enough to rank clearance risk, NOT a replacement for line-design software.
Nothing here has been validated against a utility's rating tables or a field-measured span.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..native_bridge import ieee738_ampacity, ieee738_conductor_temp
from . import dlr
from .dlr import Conductor, _air

SIGMA = 5.67e-8


@dataclass(frozen=True)
class Weather:
    ta_c: float
    wind_ms: float
    wind_from_deg: float = 0.0          # meteorological: direction the wind blows FROM (0 = north)
    sun_wm2: float = 0.0
    quality: float = 1.0                # 0..1 (sensor health / age); <1 makes the fused rating more conservative
    dist_km: float = 0.0                # distance from the span (for inverse-distance fusion)


@dataclass(frozen=True)
class Span:
    name: str
    azimuth_deg: float                  # conductor axis bearing (0 = north)
    span_m: float = 300.0
    attach_h_m: float = 30.0            # lower-attachment height above ground
    sag_ref_m: float = 6.0              # sag at ``t_ref_c``
    t_ref_c: float = 15.0
    min_clearance_m: float = 7.0        # statutory ground clearance to keep
    expansion_per_c: float = 19e-6      # ACSR-class linear expansion
    conductor: Conductor = field(default_factory=Conductor)
    static_rating_a: float = 0.0        # seasonal static rating for comparison (0 = unknown)


def wind_angle_to_conductor(wind_from_deg: float, azimuth_deg: float) -> float:
    """Angle (deg, 0..90) between the wind and the conductor axis, as IEEE 738 / CIGRE need it."""
    d = abs((wind_from_deg - azimuth_deg) % 180.0)
    return d if d <= 90.0 else 180.0 - d


# ---------------------------------------------------------------- CIGRE TB 601
def cigre_heat_terms(c: Conductor, tc: float, w: Weather, azimuth_deg: float, elev_m: float = 0.0, rough: float = 0.1):
    """(q_conv, q_rad, q_solar) W/m. ``rough`` = Rs = d/(2(D-d)); >0.05 means stranded (rough) conductor."""
    ta = w.ta_c
    tf = 0.5 * (tc + ta)
    mu, rho, lam = _air(tf, elev_m)
    nu_kin = mu / rho
    delta = math.radians(wind_angle_to_conductor(w.wind_from_deg, azimuth_deg))
    re = max(w.wind_ms, 0.0) * c.d_m / nu_kin
    if re <= 0:
        nu90 = 0.0
    elif re < 2650:
        nu90 = 0.641 * re ** 0.471
    else:
        nu90 = (0.178 if rough > 0.05 else 0.048) * re ** (0.650 if rough > 0.05 else 0.800)
    a1, b1, m1 = (0.42, 0.68, 1.08) if math.degrees(delta) <= 24 else (0.42, 0.58, 0.90)
    nu_delta = nu90 * (a1 + b1 * math.sin(delta) ** m1)
    dt = max(tc - ta, 1e-6)
    gr = 9.807 * c.d_m ** 3 * dt / ((tf + 273.15) * nu_kin ** 2)
    pr = 0.715 - 2.5e-4 * tf
    nu_nat = 0.48 * max(gr * pr, 0.0) ** 0.25
    qc = math.pi * lam * dt * max(nu_delta, nu_nat)
    qr = math.pi * c.d_m * SIGMA * c.emissivity * ((tc + 273.15) ** 4 - (ta + 273.15) ** 4)
    qs = c.absorptivity * max(w.sun_wm2, 0.0) * c.d_m
    return qc, qr, qs


def ampacity_cigre(c: Conductor, w: Weather, azimuth_deg: float, tc: float | None = None, elev_m: float = 0.0) -> float:
    tc = c.t_max_c if tc is None else tc
    qc, qr, qs = cigre_heat_terms(c, tc, w, azimuth_deg, elev_m)
    net = qc + qr - qs
    return 0.0 if net <= 0 else math.sqrt(net / c.r(tc))


def ampacity_ieee738(c: Conductor, w: Weather, azimuth_deg: float, tc: float | None = None, elev_m: float = 0.0) -> float:
    return ieee738_ampacity(c, w.ta_c, w.wind_ms, wind_angle_to_conductor(w.wind_from_deg, azimuth_deg), w.sun_wm2, tc, elev_m)


# ---------------------------------------------------------------- sag / clearance
def sag_at(span: Span, tc: float) -> float:
    """Sag (m) at conductor temperature ``tc``; arc length from the reference sag then thermal elongation."""
    s = span.span_m
    arc0 = s + 8.0 * span.sag_ref_m ** 2 / (3.0 * s)
    arc = arc0 * (1.0 + span.expansion_per_c * (tc - span.t_ref_c))
    return math.sqrt(max(3.0 * s * (arc - s) / 8.0, 0.0))


def clearance_at(span: Span, tc: float) -> float:
    return span.attach_h_m - sag_at(span, tc)


def clearance_limit_temp(span: Span) -> float:
    """Conductor temperature at which clearance falls to the statutory minimum (bisection; sag grows with temperature)."""
    lo, hi = -40.0, 300.0
    if clearance_at(span, hi) >= span.min_clearance_m:
        return hi
    if clearance_at(span, lo) < span.min_clearance_m:
        return lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if clearance_at(span, mid) >= span.min_clearance_m else (lo, mid)
    return lo


# ---------------------------------------------------------------- fusion + rating
def fuse_weather(samples: list[Weather], span: Span, floor_wind_ms: float = 0.6, conservative: bool = True) -> Weather:
    """Inverse-distance weighted ambient/sun, but wind is taken conservatively: weighted mean minus one weighted std (>= floor),
    and the angle is the one that cools LEAST (parallel to the conductor) when stations disagree by more than 45 degrees."""
    if not samples:
        return Weather(ta_c=40.0, wind_ms=floor_wind_ms, wind_from_deg=span.azimuth_deg, sun_wm2=1000.0, quality=0.0)
    wts = [max(s.quality, 0.05) / (1.0 + s.dist_km) ** 2 for s in samples]
    tw = sum(wts)
    mean = lambda f: sum(w * f(s) for w, s in zip(wts, samples)) / tw
    ta, sun, wind = mean(lambda s: s.ta_c), mean(lambda s: s.sun_wm2), mean(lambda s: s.wind_ms)
    std = math.sqrt(mean(lambda s: (s.wind_ms - wind) ** 2))
    angs = [wind_angle_to_conductor(s.wind_from_deg, span.azimuth_deg) for s in samples]
    ang = mean(lambda s: wind_angle_to_conductor(s.wind_from_deg, span.azimuth_deg))
    if conservative and (max(angs) - min(angs) > 45.0 or len(samples) == 1 and samples[0].quality < 0.5):
        ang = 0.0
    wind_eff = max(floor_wind_ms, wind - (std if conservative else 0.0)) * (0.5 + 0.5 * min(s.quality for s in samples) if conservative else 1.0)
    from_deg = (span.azimuth_deg + ang) % 360.0
    return Weather(ta, max(wind_eff, floor_wind_ms if conservative else 0.0), from_deg, sun, min(s.quality for s in samples))


@dataclass
class Rating:
    span: str
    ampacity_a: float                   # dynamic rating = min(thermal @ t_max, clearance-limited)
    thermal_a: float
    clearance_a: float
    limiting: str                       # "thermal" | "clearance"
    static_a: float
    gain_pct: float                     # headroom over the static rating
    loading_pct: float
    conductor_temp_c: float
    clearance_m: float
    level: str                          # OK | WATCH | ALARM | TRIP_RISK
    time_to_limit_s: float | None
    method: str


def rate_span(span: Span, samples: list[Weather], current_a: float, method: str = "ieee738", elev_m: float = 0.0,
              dt_s: float = 10.0, horizon_s: float = 1800.0) -> Rating:
    w = fuse_weather(samples, span)
    c = span.conductor
    amp = ampacity_ieee738 if method == "ieee738" else ampacity_cigre
    t_clr = min(clearance_limit_temp(span), c.t_max_c)
    thermal = amp(c, w, span.azimuth_deg, c.t_max_c, elev_m)
    clear_a = amp(c, w, span.azimuth_deg, t_clr, elev_m)
    rating = min(thermal, clear_a)
    ang = wind_angle_to_conductor(w.wind_from_deg, span.azimuth_deg)
    tcond = ieee738_conductor_temp(c, current_a, w.ta_c, w.wind_ms, ang, w.sun_wm2, elev_m)
    load = 100.0 * current_a / rating if rating > 0 else float("inf")
    level = "OK" if load < 80 else "WATCH" if load < 95 else "ALARM" if load < 100 else "TRIP_RISK"
    ttl = None
    if current_a > rating:                      # transient: how long until the limiting temperature is reached
        t, tc = 0.0, tcond
        t_lim = t_clr
        while t < horizon_s:
            qc, qr, qs = dlr.heat_terms(c, tc, w.ta_c, w.wind_ms, w.sun_wm2, elev_m, ang)
            tc += dt_s * (current_a ** 2 * c.r(tc) + qs - qc - qr) / c.heat_capacity_j_m_k
            t += dt_s
            if tc >= t_lim:
                ttl = t
                break
    stat = span.static_rating_a or dlr.ampacity(c, 40.0, 0.6, 1000.0)
    return Rating(span.name, rating, thermal, clear_a, "clearance" if clear_a < thermal else "thermal", stat, 100.0 * (rating / stat - 1.0), load,
                  tcond, clearance_at(span, tcond), level, ttl, method)


def congestion_alerts(ratings: list[Rating], warn_pct: float = 90.0) -> list[dict]:
    """Ranked list for the dispatcher: spans loaded above ``warn_pct`` of their *dynamic* rating."""
    out = [{"span": r.span, "level": r.level, "loading_pct": round(r.loading_pct, 1), "limit_a": round(r.ampacity_a, 1), "limiting": r.limiting,
            "time_to_limit_s": r.time_to_limit_s} for r in ratings if r.loading_pct >= warn_pct]
    return sorted(out, key=lambda a: -a["loading_pct"])


def extreme_heat_derate(c: Conductor, ta_c: float, sun_wm2: float, wind_ms: float = 0.6) -> dict:
    """MENA / 55 C+ case: ampacity versus the 40 C / 1000 W/m2 design basis."""
    base = dlr.ampacity(c, 40.0, 0.6, 1000.0)
    hot = dlr.ampacity(c, ta_c, wind_ms, sun_wm2)
    return {"design_a": base, "hot_a": hot, "derate_pct": 100.0 * (1.0 - hot / base), "ta_c": ta_c}
