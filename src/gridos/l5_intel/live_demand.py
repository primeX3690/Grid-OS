"""Integrate irregularly sampled meter power and produce advisory alert payloads."""
from __future__ import annotations

from collections import deque
from datetime import datetime
from math import isfinite

from .tariff_optimizer import IST, FlexibleLoad

WINDOW_S = 900


class LiveDemandMonitor:
    def __init__(self, contract_kva: float, *, warning_fraction: float = 0.9, max_gap_s: float = 3.0,
                 excess_inr_per_kva: float | None = None, flexible_loads: tuple[FlexibleLoad, ...] = ()):
        if not (isfinite(contract_kva) and contract_kva > 0 and 0 < warning_fraction <= 1
                and isfinite(max_gap_s) and 0 < max_gap_s < 60):
            raise ValueError("invalid live demand settings")
        if excess_inr_per_kva is not None and (not isfinite(excess_inr_per_kva) or excess_inr_per_kva < 0):
            raise ValueError("invalid excess demand rate")
        self.contract, self.warning, self.max_gap = contract_kva, warning_fraction, max_gap_s
        self.rate, self.loads = excess_inr_per_kva, tuple(flexible_loads)
        self.windows: deque[tuple[float, float, float, float]] = deque()
        self.previous: tuple[float, float, float] | None = None
        self.month = None
        self.peak = 0.0

    def clear(self) -> None:
        self.previous = None
        self.windows.clear()

    def _energy(self, start: float, stop: float, index: int) -> float:
        return sum(max(0.0, min(end, stop) - max(begin, start)) * row[index]
                   for row in self.windows for begin, end in (row[:2],))

    def observe(self, timestamp: float, kw: float, kva: float) -> dict:
        if not all(isfinite(v) for v in (timestamp, kw, kva)) or not 0 <= kw <= kva:
            raise ValueError("expected finite timestamp and import power with 0 <= kW <= kVA")
        stamp = datetime.fromtimestamp(timestamp, IST)
        month = (stamp.year, stamp.month)
        if self.previous and timestamp <= self.previous[0]:
            raise ValueError("demand samples must be chronological")
        if self.month != month:
            self.month, self.peak = month, 0.0
            self.clear()
        if self.previous:
            if timestamp - self.previous[0] > self.max_gap:
                self.clear()
            else:
                self.windows.append((self.previous[0], timestamp, self.previous[1], self.previous[2]))
        self.previous = (timestamp, kw, kva)
        start = timestamp - WINDOW_S
        while self.windows and self.windows[0][1] <= start:
            self.windows.popleft()
        covered = timestamp - self.windows[0][0] if self.windows else 0
        result = {"contract_kva": self.contract, "window_seconds": min(WINDOW_S, covered),
                  "demand_kw": None, "demand_kva": None, "alert": None}
        if covered < WINDOW_S:
            return result
        demand = self._energy(start, timestamp, 3) / WINDOW_S
        self.peak = max(self.peak, demand)
        result.update(demand_kw=self._energy(start, timestamp, 2) / WINDOW_S, demand_kva=demand)
        recent = self._energy(timestamp - 300, timestamp, 3) / 300
        earlier = self._energy(timestamp - 600, timestamp - 300, 3) / 300
        slope = (recent - earlier) / 5
        future = projected_peak = required = 0.0
        breach = None
        for minutes in range(1, 16):
            lead = minutes * 60
            future += 60 * max(0.0, recent + slope * minutes)
            projected = (self._energy(start + lead, timestamp, 3) + future) / WINDOW_S
            projected_peak = max(projected_peak, projected)
            if projected > self.contract:
                if breach is None:
                    breach = minutes
                required = max(required, (projected - self.contract) * WINDOW_S / lead)
        if max(demand, projected_peak) < self.warning * self.contract:
            return result
        selected = []
        covered_kva = 0.0
        for load in self.loads:
            if covered_kva >= required:
                break
            selected.append(load.name)
            covered_kva += load.kva
        avoidable = max(0.0, projected_peak - max(self.peak, self.contract))
        savings = (round(avoidable * self.rate, 2)
                   if self.rate is not None and breach and covered_kva >= required else None)
        text = f"15-minute demand at {100 * demand / self.contract:.0f}% of contract. Forecast peak {projected_peak:.1f} kVA."
        if breach:
            text += f" Modeled breach in {breach} min. Suggested reduction {required:.1f} kVA for the next 15 min."
        if selected:
            text += " Candidate loads: " + ", ".join(selected) + "."
        if savings is not None:
            text += f" Estimated incremental penalty avoided: INR {savings:,.2f}."
        result["alert"] = {"event": "maximum_demand_advisory", "timestamp_ist": stamp.isoformat(),
                           "severity": "projected_breach" if breach else "approaching",
                           "predicted_peak_kva": projected_peak, "lead_minutes": breach,
                           "reduction_kva": required, "suggested_loads": selected,
                           "uncovered_kva": max(0, required - covered_kva),
                           "suggested_duration_minutes": 15 if breach else None,
                           "estimated_penalty_avoided_inr": savings, "message": text}
        return result
