"""Overcurrent, distance-zone grading and breaker-failure protection models."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from gridos.native import extension as _native


_IEC_CURVES = {
    "standard_inverse": (0.14, 0.02),
    "very_inverse": (13.5, 1.0),
    "extremely_inverse": (80.0, 2.0),
    "long_time_inverse": (120.0, 1.0),
}
_IEC_ALIASES = {"si": "standard_inverse", "vi": "very_inverse", "ei": "extremely_inverse", "li": "long_time_inverse"}


def idmt_trip_time(current_a: float, pickup_a: float, tms: float = 1.0, curve: str = "standard_inverse") -> float:
    """IEC 60255 inverse-time operating time in seconds; infinity below pickup."""
    if not all(math.isfinite(x) for x in (current_a, pickup_a, tms)) or pickup_a <= 0 or tms <= 0 or current_a < 0:
        raise ValueError("current and TMS must be non-negative and pickup must be positive")
    key = _IEC_ALIASES.get(curve.lower(), curve.lower())
    if key not in _IEC_CURVES:
        raise ValueError(f"unsupported IEC inverse curve: {curve}")
    if _native is not None:
        return float(_native.idmt_trip_time(current_a, pickup_a, tms, key))
    multiple = current_a / pickup_a
    if multiple <= 1.0:
        return math.inf
    coefficient, exponent = _IEC_CURVES[key]
    return tms * coefficient / (multiple ** exponent - 1.0)


@dataclass
class IDMTOvercurrentRelay:
    pickup_a: float
    tms: float = 1.0
    curve: str = "standard_inverse"
    elapsed_s: float = 0.0
    operation_fraction: float = 0.0
    tripped: bool = False

    def __post_init__(self) -> None:
        idmt_trip_time(self.pickup_a * 2, self.pickup_a, self.tms, self.curve)

    def reset(self) -> None:
        self.elapsed_s = 0.0
        self.operation_fraction = 0.0
        self.tripped = False

    def step(self, current_a: float, dt: float) -> bool:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        if self.tripped:
            return True
        operating_time = idmt_trip_time(current_a, self.pickup_a, self.tms, self.curve)
        if math.isinf(operating_time):
            self.reset()
            return False
        self.elapsed_s += dt
        self.operation_fraction += dt / operating_time
        self.tripped = self.operation_fraction >= 1.0
        return self.tripped


@dataclass(frozen=True)
class DistanceZoneSettings:
    z1_pct: float = 80.0
    z2_pct: float = 120.0
    z3_pct: float = 200.0
    t1_s: float = 0.020
    t2_s: float = 0.300
    t3_s: float = 1.000

    def __post_init__(self) -> None:
        if not (0 < self.z1_pct < self.z2_pct < self.z3_pct):
            raise ValueError("distance-zone reaches must be positive and strictly graded")
        if not (0 <= self.t1_s < self.t2_s < self.t3_s):
            raise ValueError("distance-zone delays must be non-negative and strictly graded")


def distance_zone_trip_time(z_app: complex, z_line: complex, settings: DistanceZoneSettings | None = None) -> tuple[int | None, float]:
    """Return the innermost picked-up zone number and its graded trip delay."""
    settings = settings or DistanceZoneSettings()
    if abs(z_line) <= 0:
        raise ValueError("z_line must be non-zero")
    ratio = abs(z_app / z_line) * 100.0
    for zone, reach, delay in (
        (1, settings.z1_pct, settings.t1_s),
        (2, settings.z2_pct, settings.t2_s),
        (3, settings.z3_pct, settings.t3_s),
    ):
        if ratio <= reach:
            return zone, delay
    return None, math.inf


@dataclass
class BreakerFailureRelay:
    """ANSI 50BF timer; issues backup trips if current persists and breaker stays closed."""

    breaker_failure_time_s: float = 0.15
    backup_breakers: tuple[str, ...] = ()
    elapsed_s: float = 0.0
    backup_trip: bool = False
    backup_targets: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not math.isfinite(self.breaker_failure_time_s) or self.breaker_failure_time_s <= 0:
            raise ValueError("breaker_failure_time_s must be positive")

    def reset(self) -> None:
        self.elapsed_s = 0.0
        self.backup_trip = False
        self.backup_targets = ()

    def step(self, primary_trip: bool, breaker_open: bool, dt: float, current_persists: bool = True) -> bool:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        if self.backup_trip:
            return True
        if _native is not None:
            self.elapsed_s, should_trip = _native.breaker_failure_step(
                primary_trip, breaker_open, current_persists, self.elapsed_s, dt, self.breaker_failure_time_s,
            )
            if should_trip:
                self.backup_trip = True
                self.backup_targets = self.backup_breakers
            return self.backup_trip
        if breaker_open or not primary_trip or not current_persists:
            self.reset()
            return False
        self.elapsed_s += dt
        if self.elapsed_s >= self.breaker_failure_time_s:
            self.backup_trip = True
            self.backup_targets = self.backup_breakers
        return self.backup_trip


# Concise helper alias used by protection studies.
iec60255_trip_time = idmt_trip_time
