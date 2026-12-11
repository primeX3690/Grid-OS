"""Bidirectional DER gateway: smart-inverter grid-support functions and V2G (design note: inverter / V2G interfaces, sine-wave protection).

* ``volt_var``: IEEE 1547-2018 default Category B reactive power curve (inject at low voltage, absorb at high; dead band 0.98-1.02 pu).
* ``freq_watt``: over-frequency active-power reduction with droop and dead band (50 Hz system by default).
* ``V2GController``: a vehicle may discharge to the grid only above its reserve SoC and only while the energy still needed for the departure is guaranteed;
  charge/discharge limited by the charger; round-trip losses counted. The owner's departure requirement always wins over a grid request.
* ``thd_percent`` / ``ieee519_ok``: waveform quality of the inverter output, computed from sampled voltage; the note's "strip the routing tags and give a clean sine"
  is a hardware filter/converter job: packet tags are bookkeeping and never ride on the AC waveform, so there is nothing to strip; what must be verified is the THD.
Limits (written in the output, not hidden): these are the standard curve shapes and a controller model; no inverter, charger or standard conformance test was run.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import math
from dataclasses import dataclass

import numpy as np


def volt_var(v_pu: float, q_max_pu: float = 0.44, v1: float = 0.92, v2: float = 0.98, v3: float = 1.02, v4: float = 1.08) -> float:
    """Reactive power in per unit of rated apparent power; + = injection (capacitive)."""
    if v_pu <= v1:
        return q_max_pu
    if v_pu < v2:
        return q_max_pu * (v2 - v_pu) / (v2 - v1)
    if v_pu <= v3:
        return 0.0
    if v_pu < v4:
        return -q_max_pu * (v_pu - v3) / (v4 - v3)
    return -q_max_pu


def freq_watt(f_hz: float, p_avail_pu: float = 1.0, f_nom: float = None, deadband_hz: float = 0.03, droop: float = 0.05) -> float:
    f_nom = nominal_frequency() if f_nom is None else f_nom
    over = f_hz - f_nom - deadband_hz
    if over <= 0:
        return p_avail_pu
    return max(p_avail_pu - over / (f_nom * droop), 0.0)


def limit_apparent(p_kw: float, q_kvar: float, s_kva: float) -> tuple[float, float]:
    """Respect the inverter rating, giving priority to active power unless the grid code asks otherwise."""
    s = math.hypot(p_kw, q_kvar)
    if s <= s_kva:
        return p_kw, q_kvar
    p = max(min(p_kw, s_kva), -s_kva)
    return p, math.copysign(math.sqrt(max(s_kva ** 2 - p ** 2, 0.0)), q_kvar)


@dataclass
class V2GController:
    capacity_kwh: float = 60.0
    soc: float = 0.8
    reserve_soc: float = 0.30
    depart_h: float = 8.0
    need_soc_at_depart: float = 0.80
    max_kw: float = 7.4
    eta: float = 0.95                 # one way

    def energy_needed_kwh(self) -> float:
        return max(self.need_soc_at_depart - self.soc, 0.0) * self.capacity_kwh

    def command(self, request_kw: float, t_h: float, dt_h: float) -> float:
        """request_kw > 0 = discharge to the grid, < 0 = charge. Returns the power actually granted."""
        remaining_h = self.depart_h - t_h
        if request_kw > 0:
            floor_by_reserve = (self.soc - self.reserve_soc) * self.capacity_kwh
            # after discharging, the remaining time at full charge power must still be able to restore the departure SoC
            max_deficit = self.max_kw * self.eta * max(remaining_h - dt_h, 0.0)
            floor_by_depart = (self.soc - self.need_soc_at_depart) * self.capacity_kwh + max_deficit
            avail_kwh = max(min(floor_by_reserve, floor_by_depart), 0.0)
            p = min(request_kw, self.max_kw, avail_kwh * self.eta / dt_h)
            self.soc -= p * dt_h / self.eta / self.capacity_kwh
            return max(p, 0.0)
        p = min(-request_kw, self.max_kw, (1.0 - self.soc) * self.capacity_kwh / (self.eta * dt_h))
        self.soc += p * dt_h * self.eta / self.capacity_kwh
        return -p


def thd_percent(v: np.ndarray, fs: float, f0: float = None, max_h: int = 50) -> float:
    f0 = nominal_frequency() if f0 is None else f0
    n = int(round(fs / f0)) * int(len(v) // int(round(fs / f0)))                    # whole cycles
    x = np.asarray(v[:n], float) * np.hanning(n) if False else np.asarray(v[:n], float)
    spec = np.abs(np.fft.rfft(x)) / n * 2.0
    k0 = int(round(n * f0 / fs))
    fund = spec[k0]
    harm = math.sqrt(sum(spec[h * k0] ** 2 for h in range(2, max_h + 1) if h * k0 < len(spec)))
    return 100.0 * harm / fund if fund > 0 else float("inf")


def ieee519_ok(thd_pct: float, kv_ll: float = 0.4, individual_pct: dict | None = None) -> bool:
    """IEEE 519-2014 voltage limits at the PCC: THD 8 % up to 1 kV, 5 % to 69 kV; individual harmonics 5 % / 3 %."""
    lim_thd, lim_ind = (8.0, 5.0) if kv_ll <= 1.0 else (5.0, 3.0) if kv_ll <= 69.0 else (2.5, 1.5)
    return thd_pct <= lim_thd and all(v <= lim_ind for v in (individual_pct or {}).values())
