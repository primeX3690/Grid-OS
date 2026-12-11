"""Layer 1/3 — power discretization (quantization engine).

* ``EnergyQuantizer`` turns continuous power into integer *energy quanta* (1 packet unit = ``quantum_kwh``).
  The fractional remainder is carried, never dropped: ``quanta * quantum + residual == integral of power dt``
  to floating-point precision, so discretisation cannot create or destroy energy (tested).
* ``SinglePhasePLL`` is a multiplier-type phase-locked loop (PI loop filter) on a voltage waveform.
* ``PacketClock`` ticks every ``cycles_per_packet`` grid cycles *of the locked phase*: when the grid frequency
  moves (50 -> 49.7 Hz), the tick rate moves with it and the tick stays at a fixed phase of the voltage; a free-running
  50 Hz clock slips by whole cycles (tested).  Each tick closes a packet interval of N / f seconds, and the energy of
  that interval is quantised.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import math
from dataclasses import dataclass, field


@dataclass
class EnergyQuantizer:
    quantum_kwh: float = 1.0
    residual_kwh: float = 0.0
    total_quanta: int = 0
    total_in_kwh: float = 0.0

    def push_energy(self, kwh: float) -> int:
        """Add energy (kWh, may be negative for reverse flow); returns the whole quanta closed by it."""
        self.total_in_kwh += kwh
        self.residual_kwh += kwh
        n = math.floor(self.residual_kwh / self.quantum_kwh + 1e-12) if self.residual_kwh >= 0 else -math.floor(-self.residual_kwh / self.quantum_kwh + 1e-12)
        self.residual_kwh -= n * self.quantum_kwh
        self.total_quanta += n
        return n

    def push_power(self, power_mw: float, dt_s: float) -> int:
        return self.push_energy(power_mw * 1000.0 * dt_s / 3600.0)

    @property
    def conservation_error_kwh(self) -> float:
        return self.total_quanta * self.quantum_kwh + self.residual_kwh - self.total_in_kwh


class SinglePhasePLL:
    """x(t) = A cos(theta): phase detector e = -x sin(theta_hat); PI filter -> frequency; integrator -> theta_hat."""

    def __init__(self, fs: float, f0: float = None, kp: float = 80.0, ki: float = 3000.0, amp: float = 1.0):
        f0 = nominal_frequency() if f0 is None else f0
        self.fs, self.f0, self.kp, self.ki, self.amp = fs, f0, kp, ki, amp
        self.theta = 0.0
        self.integ = 0.0
        self.f_hat = f0
        self._e_lp = 0.0

    def step(self, x: float) -> float:
        dt = 1.0 / self.fs
        e = -x * math.sin(self.theta) / self.amp        # ~ 0.5 * sin(phase error) + 2f ripple
        self._e_lp += (e - self._e_lp) * min(1.0, 2 * math.pi * 40.0 * dt)       # light filter on the 2f ripple
        self.integ += self.ki * self._e_lp * dt
        dw = self.kp * self._e_lp + self.integ          # rad/s deviation from nominal
        self.f_hat = self.f0 + dw / (2 * math.pi)
        self.theta += (2 * math.pi * self.f0 + dw) * dt
        return self.theta

    def run(self, x) -> list[float]:
        return [self.step(float(v)) for v in x]


@dataclass
class PacketClock:
    """Emits a tick each time the locked phase has advanced by ``cycles_per_packet`` full cycles."""
    cycles_per_packet: int = 25
    _next: float = 0.0
    ticks: list = field(default_factory=list)       # (sample index, theta at tick)

    def feed(self, idx: int, theta: float) -> bool:
        if self._next == 0.0:
            self._next = (math.floor(theta / (2 * math.pi)) + 1) * 2 * math.pi        # first full-cycle boundary
            return False
        if theta >= self._next:
            self.ticks.append((idx, theta))
            self._next += 2 * math.pi * self.cycles_per_packet
            return True
        return False

    @staticmethod
    def rate_hz(f_grid: float, cycles_per_packet: int) -> float:
        return f_grid / cycles_per_packet
