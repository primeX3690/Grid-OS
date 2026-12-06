"""Layer 1 — physical components of the digital twin."""
from __future__ import annotations

import math
from dataclasses import dataclass

from gridos.common.types import GenKind, Priority


@dataclass
class Generator:
    name: str
    kind: GenKind
    p_max: float                      # MW
    p_min: float = 0.0
    inertia_h: float = 0.0            # s (synchronous machines only)
    droop_r: float = 0.05             # per-unit governor droop
    tg: float = 5.0                   # governor/turbine lag (s)
    ramp_mw_s: float = 1e9
    marginal_cost: float = 0.0        # $/MWh
    avail: float = 1.0                # availability factor (renewables)
    curtail: float = 1.0              # L4 curtailment factor (renewables)
    startup_time_s: float = 0.0
    black_start_capable: bool = False
    online: bool = True
    p_set: float = 0.0
    p: float = 0.0
    governor_deadband_hz: float = 0.0

    @property
    def synchronous(self) -> bool:
        return self.kind.synchronous

    def step(self, dt: float, df_pu: float, f_nom_hz: float = 50.0) -> float:
        if not self.online:
            self.p = 0.0
            return 0.0
        if self.synchronous:
            deadband_pu = self.governor_deadband_hz / max(f_nom_hz, 1.0)
            effective_df = math.copysign(max(abs(df_pu) - deadband_pu, 0.0), df_pu)
            target = self.p_set - (effective_df / self.droop_r) * self.p_max
            target = min(max(target, 0.0), self.p_max)
            delta = (target - self.p) * (1.0 - math.exp(-dt / self.tg))
            lim = self.ramp_mw_s * dt
            self.p += max(-lim, min(lim, delta))
        else:  # inverter-based, grid-following: no inertia, no governor; ramps up, drops instantly
            target = self.p_max * self.avail * self.curtail
            self.p = min(target, self.p + self.ramp_mw_s * dt) if self.p < target else target
        return self.p


@dataclass
class Battery:
    name: str
    e_cap_mwh: float
    p_max: float                      # MW (symmetric)
    soc: float = 0.5
    eff_rt: float = 0.92
    soc_min: float = 0.05
    soc_max: float = 0.95
    grid_forming: bool = False
    gfm_inertia_h: float = 3.0        # s, applied when grid_forming
    p: float = 0.0                    # +discharge / -charge

    def command(self, p_cmd: float) -> float:
        p_cmd = max(-self.p_max, min(self.p_max, p_cmd))
        if p_cmd > 0 and self.soc <= self.soc_min:
            p_cmd = 0.0
        if p_cmd < 0 and self.soc >= self.soc_max:
            p_cmd = 0.0
        self.p = p_cmd
        return p_cmd

    def step(self, dt: float) -> None:
        eta = math.sqrt(self.eff_rt)
        if self.p >= 0:
            d_e = self.p * dt / 3600.0 / eta
            self.soc -= d_e / self.e_cap_mwh
        else:
            d_e = -self.p * dt / 3600.0 * eta
            self.soc += d_e / self.e_cap_mwh
        self.soc = min(max(self.soc, 0.0), 1.0)

    @property
    def headroom_up(self) -> float:
        return 0.0 if self.soc <= self.soc_min else self.p_max - self.p

    @property
    def headroom_down(self) -> float:
        return 0.0 if self.soc >= self.soc_max else self.p_max + self.p


@dataclass
class LoadBlock:
    name: str
    p_mw: float
    priority: Priority = Priority.NORMAL
    connected: bool = True

    def demand(self, df_pu: float, damping: float) -> float:
        return self.p_mw * (1.0 + damping * df_pu) if self.connected else 0.0
