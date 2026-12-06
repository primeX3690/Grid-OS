"""Layer 4 — millisecond-scale local controllers (no network required).

SyntheticInertia : P = -M_v * RoCoF - K_droop * (f - f0 outside deadband)
GridForming      : voltage-source behaviour — instantly balances local load
SecondaryControl : integral load-frequency control restoring f0
UnderFrequencyLoadShedding : staged, priority-aware shedding (+ staged restore)
All controllers use only locally measured frequency -> GPS/Internet independent.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from gridos.common.types import Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Battery


@dataclass
class SIConfig:
    h_virtual_s: float = 6.0          # emulated inertia constant on battery rating
    droop_pu: float = 0.04            # battery frequency droop
    deadband_hz: float = 0.015
    filter_tau_s: float = 0.15        # RoCoF estimator low-pass


class SyntheticInertiaController:
    def __init__(self, battery: Battery, cfg: SIConfig | None = None):
        self.b, self.cfg = battery, cfg or SIConfig()
        self._f_prev: float | None = None
        self._rocof = 0.0

    def step(self, area: Area, dt: float) -> float:
        f = area.f
        if self._f_prev is None:
            self._f_prev = f
        raw = (f - self._f_prev) / dt
        self._f_prev = f
        a = dt / (self.cfg.filter_tau_s + dt)
        self._rocof += a * (raw - self._rocof)
        m_v = 2.0 * self.cfg.h_virtual_s * self.b.p_max / area.f_nom          # MW per Hz/s
        k = self.b.p_max / (self.cfg.droop_pu * area.f_nom)                    # MW per Hz
        err = f - area.f_nom
        err = 0.0 if abs(err) <= self.cfg.deadband_hz else err - (self.cfg.deadband_hz if err > 0 else -self.cfg.deadband_hz)
        return self.b.command(-m_v * self._rocof - k * err)


class GridFormingController:
    def __init__(self, battery: Battery, kp_mw_per_hz: float = 8.0):
        self.b, self.kp = battery, kp_mw_per_hz

    def step(self, area: Area, dt: float) -> float:
        others = sum(g.p for g in area.generators) + sum(x.p for x in area.batteries if x is not self.b)
        need = area.load_mw - others - area.tie_import_mw
        return self.b.command(need + self.kp * (area.f_nom - area.f))


@dataclass
class SecondaryControl:
    ki_frac: float = 0.02             # MW/(Hz*s) as fraction of online sync capacity

    def step(self, area: Area, dt: float) -> None:
        gens = [g for g in area.generators if g.online and g.synchronous]
        if not gens:
            return
        cap = sum(g.p_max for g in gens)
        inc = self.ki_frac * cap * (area.f_nom - area.f) * dt
        weights = [(g.p_max - g.p_set) if inc > 0 else g.p_set for g in gens]
        tot = sum(weights)
        if tot <= 1e-9:
            return
        for g, w in zip(gens, weights):
            g.p_set = min(max(g.p_set + inc * w / tot, g.p_min if g.p_set > 0 else 0.0), g.p_max)


@dataclass
class UnderFrequencyLoadShedding:
    stages: list = field(default_factory=lambda: [(49.0, 0.08), (48.8, 0.08), (48.6, 0.08)])
    delay_s: float = 0.2
    restore_after_s: float = 60.0
    restore_band_hz: float = 0.1
    slow_band_hz: float = 0.5         # persistent under-frequency stage (capacity shortage, not a transient)
    slow_delay_s: float = 15.0
    slow_frac: float = 0.04
    _slow_t: float = 0.0
    _armed: dict = field(default_factory=dict)
    _below_t: dict = field(default_factory=dict)
    _stable_t: float = 0.0
    shed_log: list = field(default_factory=list)

    def _shed(self, area: Area, mw: float) -> float:
        shed = 0.0
        for l in sorted([l for l in area.loads if l.connected], key=lambda x: (-int(x.priority), x.p_mw)):
            if shed >= mw or l.priority == Priority.CRITICAL:
                continue
            l.connected = False
            shed += l.p_mw
        return shed

    def step(self, area: Area, dt: float) -> float:
        total = area.total_load_mw
        shed_now = 0.0
        for i, (thr, frac) in enumerate(self.stages):
            thr = thr + (area.f_nom - 50.0)
            if area.f < thr:
                self._below_t[i] = self._below_t.get(i, 0.0) + dt
                if self._below_t[i] >= self.delay_s and not self._armed.get(i):
                    self._armed[i] = True
                    got = self._shed(area, frac * total)
                    shed_now += got
                    self.shed_log.append((area.t, thr, got))
            else:
                self._below_t[i] = 0.0
        if area.f < area.f_nom - self.slow_band_hz:
            self._slow_t += dt
            if self._slow_t >= self.slow_delay_s:
                got = self._shed(area, self.slow_frac * total)
                shed_now += got
                self._slow_t = 0.0
                self._armed["slow"] = True
                if got:
                    self.shed_log.append((area.t, area.f, got))
        else:
            self._slow_t = 0.0
        if abs(area.f - area.f_nom) < self.restore_band_hz and any(self._armed.values()):
            self._stable_t += dt
            if self._stable_t >= self.restore_after_s:
                for l in sorted([l for l in area.loads if not l.connected], key=lambda x: (int(x.priority), x.p_mw)):
                    l.connected = True
                    break
                self._stable_t = 0.0
                if all(l.connected for l in area.loads):
                    self._armed.clear()
        else:
            self._stable_t = 0.0
        return shed_now
