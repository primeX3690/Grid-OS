"""Grid-forming/following inverter response and waveform-quality helpers.

The ride-through points are configurable study settings, not a certification of a
particular plant's connection agreement or protection settings.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class RideThroughCurve:
    """Time-dependent voltage boundary in pu; direction is ``low`` or ``high``."""

    points: tuple[tuple[float, float], ...]
    direction: str = "low"

    def __post_init__(self) -> None:
        if self.direction not in ("low", "high"):
            raise ValueError("direction must be 'low' or 'high'")
        if not self.points or any(t < 0 or not 0 <= v for t, v in self.points):
            raise ValueError("curve points require non-negative times and voltages")
        if any(self.points[i][0] >= self.points[i + 1][0] for i in range(len(self.points) - 1)):
            raise ValueError("curve times must be strictly increasing")

    def boundary_pu(self, duration_s: float) -> float:
        if duration_s < 0:
            raise ValueError("duration_s must be non-negative")
        return float(np.interp(duration_s, [p[0] for p in self.points], [p[1] for p in self.points]))

    def rides_through(self, voltage_pu: float, duration_s: float) -> bool:
        boundary = self.boundary_pu(duration_s)
        return voltage_pu >= boundary if self.direction == "low" else voltage_pu <= boundary


DEFAULT_LVRT = RideThroughCurve(((0.0, 0.15), (0.15, 0.15), (0.625, 0.90), (3.0, 0.90)))
DEFAULT_HVRT = RideThroughCurve(((0.0, 1.20), (0.10, 1.20), (2.0, 1.10), (3.0, 1.10)), "high")


def thd_percent(samples, sample_rate_hz: float, fundamental_hz: float = None) -> float:
    """Return harmonic THD as a percentage using a sinusoidal least-squares fit."""
    fundamental_hz = nominal_frequency() if fundamental_hz is None else fundamental_hz
    x = np.asarray(samples, dtype=float)
    if (x.ndim != 1 or x.size < 4 or sample_rate_hz <= 0 or fundamental_hz <= 0
            or fundamental_hz >= sample_rate_hz / 2):
        raise ValueError("provide a 1-D waveform and positive sample/fundamental rates")
    max_order = int((sample_rate_hz / 2) // fundamental_hz)
    time_s = np.arange(x.size) / sample_rate_hz
    columns = [np.ones(x.size)]
    for order in range(1, max_order + 1):
        angle = 2.0 * np.pi * order * fundamental_hz * time_s
        columns.extend((np.cos(angle), np.sin(angle)))
    coefficients, *_ = np.linalg.lstsq(np.column_stack(columns), x, rcond=None)
    amplitudes = [math.hypot(coefficients[2 * order - 1], coefficients[2 * order]) for order in range(1, max_order + 1)]
    fund = amplitudes[0]
    if fund <= np.finfo(float).eps:
        raise ValueError("fundamental component is zero")
    harmonic_sq = sum(amplitude ** 2 for amplitude in amplitudes[1:])
    return 100.0 * math.sqrt(harmonic_sq) / fund


@dataclass
class GridFormingInverter:
    """RMS active-power response with VSM inertia/droop or GFL setpoint tracking.

    ``droop_pu`` is fractional frequency deviation at rated-power change (e.g.
    0.05 is 5% droop). Positive RoCoF and frequency deviations reduce output.
    """

    rated_mva: float
    mode: str = "GFM"
    f_nom_hz: float = 50.0
    v_nom_pu: float = 1.0
    p_set_mw: float = 0.0
    q_set_mvar: float = 0.0
    inertia_h_s: float = 3.0
    droop_pu: float = 0.05
    q_droop_pu: float = 0.05
    deadband_hz: float = 0.0
    response_tau_s: float = 0.05
    ramp_mw_s: float = math.inf
    lvrt: RideThroughCurve = field(default_factory=lambda: DEFAULT_LVRT)
    hvrt: RideThroughCurve = field(default_factory=lambda: DEFAULT_HVRT)
    p_mw: float = 0.0
    q_mvar: float = 0.0

    def __post_init__(self) -> None:
        self.mode = self.mode.upper()
        if self.rated_mva <= 0 or self.f_nom_hz <= 0 or self.droop_pu <= 0:
            raise ValueError("rated_mva, f_nom_hz and droop_pu must be positive")
        if self.inertia_h_s < 0 or self.q_droop_pu <= 0 or self.deadband_hz < 0:
            raise ValueError("inertia/deadband must be non-negative and q_droop_pu positive")
        if self.response_tau_s < 0 or self.ramp_mw_s <= 0:
            raise ValueError("response_tau_s must be non-negative and ramp_mw_s positive")
        if self.mode not in ("GFM", "GFL"):
            raise ValueError("mode must be 'GFM' or 'GFL'")

    def step(
        self,
        dt: float,
        frequency_hz: float,
        voltage_pu: float = 1.0,
        rocof_hz_s: float = 0.0,
        p_available_mw: float | None = None,
    ) -> float:
        """Advance one sample and return active output in MW."""
        if dt <= 0:
            raise ValueError("dt must be positive")
        p_ref = self.p_set_mw
        if self.mode == "GFM":
            df = frequency_hz - self.f_nom_hz
            df_eff = math.copysign(max(abs(df) - self.deadband_hz, 0.0), df)
            p_ref -= self.rated_mva * df_eff / (self.f_nom_hz * self.droop_pu)
            p_ref -= (2.0 * self.inertia_h_s * self.rated_mva / self.f_nom_hz) * rocof_hz_s
        if p_available_mw is not None:
            p_ref = min(p_ref, p_available_mw)
        p_ref = min(max(p_ref, -self.rated_mva), self.rated_mva)

        # Voltage-reactive-power droop; constrain apparent output by the inverter rating.
        self.q_mvar = self.q_set_mvar + self.rated_mva * (self.v_nom_pu - voltage_pu) / max(self.q_droop_pu, 1e-9)
        self.q_mvar = min(max(self.q_mvar, -self.rated_mva), self.rated_mva)
        p_limit = math.sqrt(max(self.rated_mva ** 2 - self.q_mvar ** 2, 0.0))
        p_ref = min(max(p_ref, -p_limit), p_limit)
        alpha = 1.0 if self.response_tau_s <= 0 else 1.0 - math.exp(-dt / self.response_tau_s)
        delta = (p_ref - self.p_mw) * alpha
        ramp = self.ramp_mw_s * dt
        self.p_mw += min(max(delta, -ramp), ramp)
        return self.p_mw

    def rides_through(self, voltage_pu: float, duration_s: float) -> bool:
        """Check configured LVRT/HVRT envelope at the supplied voltage and duration."""
        return self.lvrt.rides_through(voltage_pu, duration_s) and self.hvrt.rides_through(voltage_pu, duration_s)


# Short alias retained for callers that prefer the model name over its role.
InverterGFM = GridFormingInverter
