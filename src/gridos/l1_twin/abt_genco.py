"""15-minute ABT schedule ingestion and advisory ramp/deviation analysis."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Callable, Iterable, TextIO

BLOCK_MINUTES = 15
IST = timezone(timedelta(hours=5, minutes=30), "IST")
KINDS = ("THERMAL", "HYDRO", "SOLAR", "WIND", "BESS")
DSM_METHODS = ("TRACK_ONLY", "GENERAL_SELLER_2024_MODEL", "SOLAR_SELLER_2024_MODEL", "WIND_SELLER_2024_MODEL")


@dataclass(frozen=True)
class Generator:
    kind: str
    min_mw: float
    max_mw: float
    ramp_up_mw_min: float
    ramp_down_mw_min: float
    dsm_method: str = "TRACK_ONLY"
    ws_x_pct: float | None = None

    def __post_init__(self):
        if self.kind not in KINDS or self.dsm_method not in DSM_METHODS:
            raise ValueError("unknown generator or DSM method")
        if not all(isfinite(x) for x in (self.min_mw, self.max_mw, self.ramp_up_mw_min, self.ramp_down_mw_min)):
            raise ValueError("generator capability must be finite")
        if not 0 <= self.min_mw <= self.max_mw or min(self.ramp_up_mw_min, self.ramp_down_mw_min) < 0:
            raise ValueError("invalid generator capability or ramp limits")
        eligible = {"GENERAL_SELLER_2024_MODEL": {"THERMAL", "HYDRO"}, "SOLAR_SELLER_2024_MODEL": {"SOLAR"},
                    "WIND_SELLER_2024_MODEL": {"WIND"}}
        if self.dsm_method in eligible and self.kind not in eligible[self.dsm_method]:
            raise ValueError("the configured DSM method does not cover this generator class")
        if self.ws_x_pct is not None and not 0 <= self.ws_x_pct <= 100:
            raise ValueError("ws_x_pct must be in [0, 100]")


@dataclass(frozen=True)
class ScheduleBlock:
    timestamp: datetime
    schedule_mw: float
    available_mw: float
    actual_mw: float
    frequency_hz: float = 50.0
    reference_rate_inr_kwh: float = 0.0

    def __post_init__(self):
        stamp = self.timestamp.astimezone(IST) if self.timestamp.tzinfo else self.timestamp.replace(tzinfo=IST)
        if stamp.minute % BLOCK_MINUTES or stamp.second or stamp.microsecond:
            raise ValueError("ABT blocks must start on a 15-minute IST boundary")
        object.__setattr__(self, "timestamp", stamp)
        powers = (self.schedule_mw, self.available_mw, self.actual_mw, self.reference_rate_inr_kwh)
        if not all(isfinite(x) and x >= 0 for x in powers) or not 40 <= self.frequency_hz <= 70:
            raise ValueError("invalid ABT power, frequency or settlement rate")


def read_schedule(source: TextIO) -> list[ScheduleBlock]:
    blocks = []
    reader = csv.DictReader(source)
    required = {"timestamp", "schedule_mw", "available_mw", "actual_mw"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("ABT CSV requires timestamp, schedule_mw, available_mw and actual_mw")
    for row_number, row in enumerate(reader, 2):
        try:
            blocks.append(ScheduleBlock(datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")),
                                        float(row["schedule_mw"]), float(row["available_mw"]), float(row["actual_mw"]),
                                        float(row.get("frequency_hz") or 50), float(row.get("reference_rate_inr_kwh") or 0)))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"ABT CSV row {row_number}: {exc}") from exc
    return blocks


def analyze_schedule(blocks: Iterable[ScheduleBlock], generator: Generator, *,
                     initial_mw: float | None = None,
                     settle: Callable[[Generator, ScheduleBlock, float], float | None] | None = None) -> list[dict]:
    """Advisory target nearest the schedule for each block given current capability."""
    output = []
    prior_timestamp = None
    prior = initial_mw
    prior_actual = initial_mw
    if prior is not None and (not isfinite(prior) or not 0 <= prior <= generator.max_mw):
        raise ValueError("initial output must be within generator capability")
    for block in blocks:
        if prior_timestamp is not None and block.timestamp - prior_timestamp != timedelta(minutes=BLOCK_MINUTES):
            raise ValueError("ABT blocks must be consecutive")
        previous = block.actual_mw if prior is None else prior
        actual_ramp = (block.actual_mw - prior_actual) / BLOCK_MINUTES if prior_actual is not None else None
        upper = min(generator.max_mw, block.available_mw)
        lower = min(generator.min_mw, upper)
        ramp_min = max(lower, previous - generator.ramp_down_mw_min * BLOCK_MINUTES)
        ramp_max = min(upper, previous + generator.ramp_up_mw_min * BLOCK_MINUTES)
        feasible = ramp_min <= ramp_max
        target = min(ramp_max, max(ramp_min, block.schedule_mw)) if feasible else None
        if generator.kind == "BESS":
            # Energy availability requires a storage dispatch model and site SoC input.
            target = None
        baseline = settle(generator, block, block.actual_mw) if settle is not None else None
        modeled = settle(generator, block, target) if target is not None and settle is not None else None
        output.append({"timestamp": block.timestamp.isoformat(), "block_ist": 1 + (block.timestamp.hour * 60 + block.timestamp.minute) // 15,
                       "schedule_mw": block.schedule_mw, "available_mw": block.available_mw, "actual_mw": block.actual_mw,
                       "advisory_mw": target, "ramp_feasible": feasible,
                       "actual_ramp_mw_min": actual_ramp,
                       "actual_ramp_violation": (not -generator.ramp_down_mw_min <= actual_ramp <= generator.ramp_up_mw_min)
                       if actual_ramp is not None else None,
                       "actual_deviation_mwh": (block.actual_mw - block.schedule_mw) / 4,
                       "modeled_deviation_mwh": (target - block.schedule_mw) / 4 if target is not None else None,
                       "baseline_payable_inr": baseline, "modeled_payable_inr": modeled})
        prior_timestamp = block.timestamp
        prior = block.actual_mw if target is None else target
        prior_actual = block.actual_mw
    if not output:
        raise ValueError("provide at least one ABT block")
    return output
