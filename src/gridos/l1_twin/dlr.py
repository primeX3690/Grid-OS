"""Dynamic line rating: IEEE 738-style steady-state and transient conductor heat balance.

Used by the GCC hot-climate studies (heat limits on feeders), by L5 overload prediction and usable
for any overhead line. Formulas are the IEEE 738 steady-state forms (forced + natural convection, radiation, solar gain,
resistance linear in temperature). Parameters default to a 26/7 ACSR "Drake"-class conductor; replace them with the line's own data.
Not validated against a utility's rating tables (none available here): see docs/DOMAINS.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Conductor:
    name: str = "ACSR-Drake-class"
    d_m: float = 0.02814            # outside diameter
    r25: float = 7.283e-5           # ohm/m at 25 C
    r75: float = 8.688e-5           # ohm/m at 75 C
    emissivity: float = 0.8
    absorptivity: float = 0.8
    t_max_c: float = 100.0          # emergency conductor temperature
    t_normal_c: float = 75.0

    def r(self, tc: float) -> float:
        return self.r25 + (self.r75 - self.r25) * (tc - 25.0) / 50.0

    @property
    def heat_capacity_j_m_k(self) -> float:
        # Drake: ~1.37 kg/m, aluminium+steel mix ~ 0.9 kJ/kg.K -> ~1.2 kJ/m.K; order of magnitude for the transient model
        return 1.2e3


def _air(tf: float, elev_m: float):
    mu = 1.458e-6 * (tf + 273.0) ** 1.5 / (tf + 383.4)
    rho = (1.293 - 1.525e-4 * elev_m + 6.379e-9 * elev_m ** 2) / (1.0 + 0.00367 * tf)
    k = 2.424e-2 + 7.477e-5 * tf - 4.407e-9 * tf ** 2
    return mu, rho, k


def heat_terms(c: Conductor, tc: float, ta: float, wind_ms: float, sun_wm2: float, elev_m: float = 0.0, wind_angle_deg: float = 90.0):
    """(q_convective, q_radiated, q_solar) in W/m at conductor temperature ``tc``."""
    dt = max(tc - ta, 1e-6)
    mu, rho, k = _air(0.5 * (tc + ta), elev_m)
    phi = math.radians(wind_angle_deg)
    kang = 1.194 - math.cos(phi) + 0.194 * math.cos(2 * phi) + 0.368 * math.sin(2 * phi)
    nre = c.d_m * rho * max(wind_ms, 0.0) / mu
    qc1 = (1.01 + 1.35 * nre ** 0.52) * k * kang * dt            # IEEE 738-2012 constants
    qc2 = 0.754 * nre ** 0.6 * k * kang * dt
    qcn = 3.645 * math.sqrt(rho) * c.d_m ** 0.75 * dt ** 1.25
    qc = max(qc1, qc2, qcn)
    qr = 17.8 * c.d_m * c.emissivity * (((tc + 273.0) / 100.0) ** 4 - ((ta + 273.0) / 100.0) ** 4)   # = 0.0178 * D[mm] * eps * (...)
    qs = c.absorptivity * max(sun_wm2, 0.0) * c.d_m
    return qc, qr, qs


def ampacity(c: Conductor, ta: float, wind_ms: float = 0.6, sun_wm2: float = 1000.0, tc: float | None = None, elev_m: float = 0.0) -> float:
    """Steady-state current (A) that holds the conductor at ``tc`` (default: its emergency limit)."""
    tc = c.t_max_c if tc is None else tc
    qc, qr, qs = heat_terms(c, tc, ta, wind_ms, sun_wm2, elev_m)
    return math.sqrt(max(qc + qr - qs, 0.0) / c.r(tc))


def conductor_temperature(c: Conductor, i_a: float, ta: float, wind_ms: float = 0.6, sun_wm2: float = 1000.0, elev_m: float = 0.0) -> float:
    """Steady-state conductor temperature (C) for a current (bisection on the heat balance; capped at 250 C)."""
    lo, hi = ta, 250.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        qc, qr, qs = heat_terms(c, mid, ta, wind_ms, sun_wm2, elev_m)
        if i_a ** 2 * c.r(mid) + qs - qc - qr > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def temperature_trajectory(c: Conductor, currents_a, ta: float, dt_s: float = 10.0, wind_ms: float = 0.6, sun_wm2: float = 1000.0, t0: float | None = None):
    """Transient: m*Cp dTc/dt = I^2 R + qs - qc - qr (explicit Euler; dt <= 30 s is stable for the default conductor)."""
    tc = ta + 5.0 if t0 is None else t0
    out = []
    for i in currents_a:
        qc, qr, qs = heat_terms(c, tc, ta, wind_ms, sun_wm2)
        tc += dt_s * (i * i * c.r(tc) + qs - qc - qr) / c.heat_capacity_j_m_k
        out.append(tc)
    return out


def rating_mva(c: Conductor, kv_ll: float, ta: float, **kw) -> float:
    return math.sqrt(3.0) * kv_ll * ampacity(c, ta, **kw) / 1000.0


def three_phase_mva_static(c: Conductor, kv_ll: float, ta_design: float = 40.0, wind_ms: float = 0.6, sun_wm2: float = 1000.0) -> float:
    """What a static (worst-case) rating looks like: one ambient for all hours."""
    return rating_mva(c, kv_ll, ta_design, wind_ms=wind_ms, sun_wm2=sun_wm2)


def extreme_heat_ampacity(c: "Conductor", ta_c: float = 55.0, sun_wm2: float = 1100.0, wind_ms: float = 0.6) -> dict:
    """MENA pack: ampacity at 55 C+ ambient and peak irradiance against the 40 C / 1000 W/m2 design basis (details: ``dlr_realtime.extreme_heat_derate``)."""
    from .dlr_realtime import extreme_heat_derate
    return extreme_heat_derate(c, ta_c, sun_wm2, wind_ms)
