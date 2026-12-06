"""Layer 4 — generator protection (under/over-frequency, under/over-voltage) with definite-time stages.

THRESHOLDS ARE ILLUSTRATIVE DEFAULTS (typical orders of magnitude), not any operator's or machine's settings: load the real
ones from the grid code / machine data. Stages are in 50 Hz-equivalent terms and scale with the area's nominal frequency.
Coordination matters: the under-frequency load-shedding ladder (49.0 Hz and below) must act *before* these stages, otherwise
generator trips feed on themselves (tested in tests/test_protection.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GenProtectionConfig:
    under_freq: list = field(default_factory=lambda: [(47.5, 0.5), (48.0, 20.0), (48.5, 90.0)])   # (Hz below, delay s)
    over_freq: list = field(default_factory=lambda: [(51.5, 5.0)])
    under_volt: list = field(default_factory=lambda: [(0.80, 0.5), (0.85, 3.0)])                   # (pu below, delay s)
    over_volt: list = field(default_factory=lambda: [(1.15, 1.0)])
    # volts-per-hertz (over-fluxing): trip when the thermal accumulator  sum((M^2 - pickup^2) dt)  reaches K, M = (V/Vn) / (f/fn)
    v_hz: list = field(default_factory=lambda: [(1.10, 1.4)])          # (pickup pu, K)  -> M = 1.2 trips in ~6 s, M = 1.4 in ~1.9 s
    v_hz_cool_s: float = 300.0                                          # accumulator cools back to zero in about this time when M <= pickup


class GeneratorProtection:
    def __init__(self, cfg: GenProtectionConfig | None = None):
        self.cfg = cfg or GenProtectionConfig()
        self._timers: dict = {}
        self.trips: list = []           # (t, area, gen, reason)

    def _hit(self, key, cond: bool, delay: float, dt: float) -> bool:
        if not cond:
            self._timers[key] = 0.0
            return False
        self._timers[key] = self._timers.get(key, 0.0) + dt
        return self._timers[key] >= delay - 1e-9

    def step(self, t: float, dt: float, areas: dict, vm_by_gen: dict | None = None) -> list:
        """areas: name -> Area. vm_by_gen: optional (area, gen name) -> terminal voltage pu."""
        tripped = []
        for an, a in areas.items():
            if not a.energized:
                continue
            fq = 50.0 + (a.f - a.f_nom) * 50.0 / a.f_nom                 # 50 Hz-equivalent
            for g in list(a.generators):
                if not g.online or not g.synchronous:
                    continue
                reason = None
                for i, (th, d) in enumerate(self.cfg.under_freq):
                    if self._hit((an, g.name, "uf", i), fq < th, d, dt):
                        reason = f"under-frequency < {th} Hz for {d} s"
                for i, (th, d) in enumerate(self.cfg.over_freq):
                    if self._hit((an, g.name, "of", i), fq > th, d, dt):
                        reason = f"over-frequency > {th} Hz for {d} s"
                v = None if vm_by_gen is None else vm_by_gen.get((an, g.name))
                if v is not None:
                    for i, (th, d) in enumerate(self.cfg.under_volt):
                        if self._hit((an, g.name, "uv", i), v < th, d, dt):
                            reason = f"under-voltage < {th} pu for {d} s"
                    for i, (th, d) in enumerate(self.cfg.over_volt):
                        if self._hit((an, g.name, "ov", i), v > th, d, dt):
                            reason = f"over-voltage > {th} pu for {d} s"
                    m_vhz = v / max(a.f / a.f_nom, 1e-3)
                    for i, (pick, k) in enumerate(self.cfg.v_hz):
                        key = (an, g.name, "vhz", i)
                        h = self._timers.get(key, 0.0)
                        h = h + (m_vhz * m_vhz - pick * pick) * dt if m_vhz > pick else max(0.0, h - k / self.cfg.v_hz_cool_s * dt)
                        self._timers[key] = h
                        if h >= k - 1e-9:
                            reason = f"volts/Hz {m_vhz:.2f} pu above {pick} pu (thermal limit)"
                if reason:
                    lost = a.trip_generator(g.name)
                    self.trips.append((round(t, 2), an, g.name, reason))
                    tripped.append((an, g.name, lost, reason))
        return tripped


# ---- stand-alone machine relays (fed with terminal measurements) ----------------------------------------------------------
@dataclass
class VoltsPerHzRelay:
    """Single-machine V/Hz (ANSI 24) relay with the same thermal accumulator as GeneratorProtection."""
    pickup: float = 1.10
    k: float = 1.4
    cool_s: float = 300.0
    heat: float = 0.0
    tripped_at: float | None = None

    def step(self, t: float, dt: float, v_pu: float, f_pu: float = 1.0) -> bool:
        m = v_pu / max(f_pu, 1e-3)
        self.heat = self.heat + (m * m - self.pickup ** 2) * dt if m > self.pickup else max(0.0, self.heat - self.k / self.cool_s * dt)
        if self.tripped_at is None and self.heat >= self.k:
            self.tripped_at = t
        return self.tripped_at is not None


@dataclass
class LossOfSyncConfig:
    r_outer: float = 0.20                 # outer blinder |R| (pu); for equal voltages R = (xt/2) cot(delta/2): 0.20 ~ 120 deg
    r_inner: float = 0.094                # inner blinder |R|; ~ 150 deg
    x_lo: float = -0.30                   # the swing must cross inside this reactance window (the 'zone': generator + step-up + part of the line)
    x_hi: float = 0.80
    t_min_s: float = 0.03                 # transit time outer -> inner above which the movement is a swing (a fault jumps in < 1 cycle)
    slips_to_trip: int = 1


class LossOfSyncRelay:
    """Loss-of-synchronism (ANSI 78, out-of-step) relay: two parallel blinders on the apparent resistance R of Z = Vt/I, with a
    reactance window. A swing that spends >= t_min between the blinders and then crosses R = 0 to the other side is a pole slip;
    entering the inner blinder faster than t_min is treated as a fault and blocks the element until Z leaves the outer blinder.
    A swing that returns to its entry side without crossing is a stable swing and resets. Limits: a slip faster than 30 deg per
    t_min (about 5 Hz slip for the default) is missed; settings here are illustrative, not machine-specific."""

    def __init__(self, cfg: LossOfSyncConfig | None = None):
        self.cfg = cfg or LossOfSyncConfig()
        self.state = "IDLE"
        self._t_enter = 0.0
        self._side = 0
        self.slips: list = []
        self.tripped_at: float | None = None
        self.blocked_faults = 0

    def step(self, t: float, z: complex) -> bool:
        c = self.cfg
        r, x = z.real, z.imag
        in_zone = c.x_lo <= x <= c.x_hi
        inside_out = abs(r) <= c.r_outer and in_zone
        inside_in = abs(r) <= c.r_inner and in_zone
        if self.state == "IDLE":
            if inside_out:
                self.state, self._t_enter, self._side = "OUTER", t, (1 if r > 0 else -1)
                if inside_in:                                           # jumped straight through both blinders: fault
                    self.state = "FAULT"; self.blocked_faults += 1
        elif self.state == "OUTER":
            if not inside_out:
                self.state = "IDLE"                                     # left on the same side: stable swing
            elif inside_in:
                if t - self._t_enter >= c.t_min_s:
                    self.state = "ARMED"
                else:
                    self.state = "FAULT"; self.blocked_faults += 1
        elif self.state == "ARMED":
            if not inside_out:
                if (1 if r > 0 else -1) != self._side:                  # exited on the other side: pole slip
                    self.slips.append(round(t, 4)); self.state = "IDLE"
                else:
                    self.state = "IDLE"
            elif (1 if r > 0 else -1) != self._side and abs(r) <= c.r_inner:
                self.slips.append(round(t, 4)); self.state = "SLIPPED"
        elif self.state == "SLIPPED":
            if not inside_out:
                self.state = "IDLE"
        elif self.state == "FAULT":
            if not inside_out:
                self.state = "IDLE"
        if self.tripped_at is None and len(self.slips) >= c.slips_to_trip:
            self.tripped_at = t
        return self.tripped_at is not None
