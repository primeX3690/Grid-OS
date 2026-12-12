"""Indian industrial ToD billing, 15-minute demand alerts and offline BESS dispatch."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from math import isfinite
from typing import Iterable

from .tariffs import ALL_HOURS, Band, TariffPlan, rate_at, validate_plan

IST = timezone(timedelta(hours=5, minutes=30), "IST")
WINDOW_MINUTES = 15
UTILITIES = ("UPPCL", "MSEDCL", "GUVNL", "BESCOM")


def local_time(timestamp: datetime) -> datetime:
    """A timestamp without an explicit offset is interpreted as Indian local time."""
    return timestamp.astimezone(IST) if timestamp.tzinfo else timestamp.replace(tzinfo=IST)


@dataclass(frozen=True)
class PowerFactorSlab:
    minimum_pf: float
    energy_adjustment_pct: float

    def __post_init__(self):
        if not 0 <= self.minimum_pf <= 1 or not -100 <= self.energy_adjustment_pct <= 100:
            raise ValueError("PF slab thresholds are 0–1 and charge adjustments are -100–100%")


@dataclass(frozen=True)
class IndustrialTariff:
    utility: str
    bands: tuple[Band, ...]
    contract_kva: float
    excess_inr_per_kva: float
    demand_inr_per_kva: float = 0.0
    fixed_monthly_inr: float = 0.0
    energy_basis: str = "kVAh"
    minimum_billed_demand_fraction: float = 0.0
    reference: str = "User-supplied tariff assumptions"
    pf_slabs: tuple[PowerFactorSlab, ...] = ()

    def __post_init__(self):
        if self.utility not in UTILITIES or self.energy_basis not in ("kWh", "kVAh"):
            raise ValueError("unknown utility or energy billing unit")
        amounts = (self.contract_kva, self.excess_inr_per_kva, self.demand_inr_per_kva, self.fixed_monthly_inr)
        if not all(isfinite(x) and x >= 0 for x in amounts) or self.contract_kva <= 0:
            raise ValueError("contract demand must be positive and tariff charges finite and nonnegative")
        if not 0 <= self.minimum_billed_demand_fraction <= 1:
            raise ValueError("minimum billed demand fraction must be in [0, 1]")
        if any(not isfinite(b.rate) for b in self.bands):
            raise ValueError("energy rates must be finite")
        errors = validate_plan(self.energy_plan)
        if errors:
            raise ValueError(errors[0])
        if len({s.minimum_pf for s in self.pf_slabs}) != len(self.pf_slabs):
            raise ValueError("duplicate power factor threshold")

    def power_factor_adjustment_pct(self, pf: float | None) -> float:
        slab = max((s for s in self.pf_slabs if pf is not None and pf >= s.minimum_pf),
                   key=lambda s: s.minimum_pf, default=None)
        return slab.energy_adjustment_pct if slab else 0.0

    @property
    def energy_plan(self) -> TariffPlan:
        return TariffPlan(self.utility, "INR", self.bands, note=self.reference)

    @classmethod
    def from_mapping(cls, data: dict) -> IndustrialTariff:
        fields = dict(data)
        bands = []
        for row in fields.pop("bands"):
            bands.append(Band(name=row["name"], hours=tuple(row["hours"]), rate=Decimal(str(row["inr_per_unit"])),
                              days=row.get("days", "all"), months=tuple(row.get("months", range(1, 13)))))
        slabs = tuple(PowerFactorSlab(**s) for s in fields.pop("pf_slabs", ()))
        return cls(bands=tuple(bands), pf_slabs=slabs, **fields)


# Illustrative class and time bands, with inland business-day assumptions. Actual orders are site inputs.
_DEMO_RATES = {
    "UPPCL": (6.4, 7.7, 9.2, tuple(range(18, 23))),
    "MSEDCL": (6.3, 8.1, 10.1, (9, 10, 11, 18, 19, 20, 21)),
    "GUVNL": (5.9, 7.3, 8.9, (7, 8, 9, 18, 19, 20, 21)),
    "BESCOM": (6.2, 7.8, 9.4, (6, 7, 8, 9, 18, 19, 20, 21)),
}


def demo_tariff(utility: str, contract_kva: float = 500.0) -> IndustrialTariff:
    if utility not in _DEMO_RATES:
        raise ValueError(f"choose a utility from {', '.join(UTILITIES)}")
    low, flat, high, peak = _DEMO_RATES[utility]
    off = tuple(range(6))
    standard = tuple(h for h in ALL_HOURS if h not in off and h not in peak)
    bands = tuple(Band(name, hours, Decimal(str(rate))) for name, hours, rate in
                  (("Off-peak", off, low), ("Standard", standard, flat), ("Peak", peak, high)))
    return IndustrialTariff(utility, bands, contract_kva, 600.0, 325.0, minimum_billed_demand_fraction=0.75,
                            reference=f"{utility} illustrative demo rates (unverified)")


@dataclass(frozen=True)
class FlexibleLoad:
    name: str
    kva: float

    def __post_init__(self):
        if not self.name or not isfinite(self.kva) or self.kva <= 0:
            raise ValueError("flexible loads need a name and positive kVA")


@dataclass(frozen=True)
class DemandAlert:
    lead_minutes: int
    predicted_kva: float
    contract_kva: float
    recommended_shift_kva: float
    suggested_loads: tuple[str, ...]
    uncovered_kva: float


class MaxDemandGuard:
    def __init__(self, contract_kva: float, *, sample_minutes: int = 1,
                 flexible_loads: Iterable[FlexibleLoad] = ()):
        if sample_minutes not in (1, 15) or not isfinite(contract_kva) or contract_kva <= 0:
            raise ValueError("positive contract demand and 1 or 15 minute samples required")
        self.contract_kva, self.sample_minutes = contract_kva, sample_minutes
        self._points: deque[float] = deque(maxlen=WINDOW_MINUTES // sample_minutes)
        self._last: datetime | None = None
        self.loads = tuple(flexible_loads)

    @property
    def demand_kva(self) -> float | None:
        return sum(self._points) / len(self._points) if len(self._points) == self._points.maxlen else None

    def observe(self, timestamp: datetime, kva: float, forecast_kva: Iterable[float] | None = None) -> DemandAlert | None:
        timestamp = local_time(timestamp)
        step = timedelta(minutes=self.sample_minutes)
        if not isfinite(kva) or kva < 0 or self._last is not None and timestamp <= self._last:
            raise ValueError("demand samples must be finite, nonnegative and chronological")
        if self._last is not None and timestamp - self._last != step:
            self._points.clear()
        self._last = timestamp
        self._points.append(kva)
        if self.demand_kva is None:
            return None
        count = self._points.maxlen
        assert count is not None
        if forecast_kva is None:
            history = tuple(self._points)[-6:]
            trend = (history[-1] - history[0]) / max(1, len(history) - 1)
            forecast = [max(0.0, kva + trend * i) for i in range(1, count + 1)]
        else:
            forecast = list(forecast_kva)
            if len(forecast) != count or any(not isfinite(v) or v < 0 for v in forecast):
                raise ValueError("supply one nonnegative kVA forecast per sample over the next 15 minutes")
        projected = deque(self._points, maxlen=count)
        first = None
        peak = required = 0.0
        for i, value in enumerate(forecast, 1):
            projected.append(value)
            predicted = sum(projected) / count
            peak = max(peak, predicted)
            if predicted > self.contract_kva:
                if first is None:
                    first = i * self.sample_minutes
                required = max(required, (predicted - self.contract_kva) * count / i)
        if first is None:
            return None
        names, remaining = [], required
        for load in self.loads:
            if remaining <= 0:
                break
            names.append(load.name)
            remaining -= load.kva
        return DemandAlert(first, peak, self.contract_kva, required, tuple(names), max(0.0, remaining))


@dataclass(frozen=True)
class Battery:
    capacity_kwh: float
    power_kw: float
    round_trip_efficiency: float = 0.9
    initial_soc_fraction: float = 0.5

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in (self.capacity_kwh, self.power_kw)):
            raise ValueError("BESS energy and power must be positive")
        if not 0 < self.round_trip_efficiency <= 1 or not 0 <= self.initial_soc_fraction <= 1:
            raise ValueError("invalid BESS efficiency or initial state of charge")


def billing_windows(timestamps: list[datetime], sample_minutes: int):
    """Return full trailing windows contained within one local billing month."""
    width = WINDOW_MINUTES // sample_minutes
    start = 0
    for end, timestamp in enumerate(timestamps):
        if end and timestamp.month != timestamps[end - 1].month:
            start = end
        if end - start + 1 >= width:
            yield (timestamp.year, timestamp.month), range(end + 1 - width, end + 1)


def optimize_battery(timestamps: list[datetime], net_kw: list[float], power_factor: list[float],
                     tariff: IndustrialTariff, sample_minutes: int, battery: Battery) -> list[float]:
    """Minimize energy and monthly demand charges with a cyclic state-of-charge constraint."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    n = len(timestamps)
    # Per interval: import, charge, discharge, ending state of charge, spilled surplus solar.
    months = sorted({(stamp.year, stamp.month) for stamp in timestamps})
    peak_var = {month: 5 * n + 2 * j for j, month in enumerate(months)}
    size = 5 * n + 2 * len(months)
    objective = np.zeros(size)
    bounds = []
    hours = sample_minutes / 60
    energy_plan = tariff.energy_plan
    eta = battery.round_trip_efficiency ** 0.5
    initial = battery.capacity_kwh * battery.initial_soc_fraction
    equality, inequality = [], []

    for i, (stamp, load, pf) in enumerate(zip(timestamps, net_kw, power_factor)):
        grid, charge, discharge, soc, spill = range(5 * i, 5 * i + 5)
        factor = 1 / pf if tariff.energy_basis == "kVAh" else 1
        objective[grid] = float(rate_at(energy_plan, stamp)) * hours * factor
        objective[charge] = 1e-4 * hours
        objective[discharge] = 1e-4 * hours
        soc_bounds = (initial, initial) if i == n - 1 else (0.0, battery.capacity_kwh)
        bounds.extend(((0, None), (0, battery.power_kw), (0, battery.power_kw), soc_bounds, (0, max(0, -load))))
        equality.append(([(grid, 1), (charge, -1), (discharge, 1), (spill, -1)], load))
        state_row = [(soc, 1), (charge, -hours * eta), (discharge, hours / eta)]
        if i:
            state_row.append((soc - 5, -1))
        equality.append((state_row, 0.0 if i else initial))
    for month in months:
        peak = peak_var[month]
        objective[peak:peak + 2] = (tariff.demand_inr_per_kva, tariff.excess_inr_per_kva)
        bounds.extend(((tariff.contract_kva * tariff.minimum_billed_demand_fraction, None), (0, None)))
    for month, window in billing_windows(timestamps, sample_minutes):
        peak = peak_var[month]
        terms = [(5 * i, 1 / (len(window) * power_factor[i])) for i in window]
        inequality.append((terms + [(peak, -1)], 0))
        inequality.append((terms + [(peak + 1, -1)], tariff.contract_kva))

    def to_sparse(rows):
        if not rows:
            return None, None
        rr, cc, values, rhs = [], [], [], []
        for row, (entries, limit) in enumerate(rows):
            for col, value in entries:
                rr.append(row)
                cc.append(col)
                values.append(value)
            rhs.append(limit)
        return coo_matrix((values, (rr, cc)), shape=(len(rows), size)).tocsr(), rhs

    eq, b_eq = to_sparse(equality)
    ub, b_ub = to_sparse(inequality)
    result = linprog(objective, A_eq=eq, b_eq=b_eq, A_ub=ub, b_ub=b_ub, bounds=bounds,
                     method="highs", options={"time_limit": 30})
    if not result.success:
        raise ValueError(f"BESS dispatch did not converge: {result.message}")
    return np.maximum(result.x[0:5 * n:5], 0).tolist()
