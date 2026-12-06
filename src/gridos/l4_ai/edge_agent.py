"""Layer 4 — autonomous edge agent (self-healing, works with comms/GPS down).

Time base: the agent only uses the local integration step `dt`; the frequency
itself is the synchronisation reference, so no GPS/NTP is needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from gridos.l1_twin.area import Area
from .controllers import (SIConfig, SecondaryControl, SyntheticInertiaController,
                          UnderFrequencyLoadShedding)


@dataclass
class EdgeAgent:
    area: Area
    synthetic_inertia: bool = True
    secondary: bool = True
    ufls: bool = True
    si_cfg: SIConfig = field(default_factory=SIConfig)
    comms_up: bool = True
    dispatch_timeout_s: float = 30.0     # remote orders older than this are ignored
    setpoints: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._lfc = SecondaryControl()
        self._ufls = UnderFrequencyLoadShedding()
        self._last_dispatch_t = -1e9
        self._announced = False
        self.actions: list = []
        self.events: list = []
        self._build_si()

    def _build_si(self) -> None:
        self._si = [SyntheticInertiaController(b, self.si_cfg) for b in self.area.batteries if not b.grid_forming]

    def reconfigure(self, si_cfg: SIConfig | None = None, ufls_stages: list | None = None) -> None:
        """Hot-retune (used by the regulatory sandbox) without losing controller state."""
        if si_cfg is not None:
            self.si_cfg = si_cfg
            for c in self._si:
                c.cfg = si_cfg
        if ufls_stages is not None:
            self._ufls.stages = list(ufls_stages)

    def receive_dispatch(self, setpoints: dict) -> bool:
        """Remote orders are accepted only while comms are up; local safety loops never wait for them."""
        if not self.comms_up:
            return False
        self.setpoints = dict(setpoints)
        self._last_dispatch_t = self.area.t
        for name, p in setpoints.items():
            for g in self.area.generators:
                if g.name == name and g.synchronous:
                    g.p_set = p
        return True

    @property
    def autonomous(self) -> bool:
        return (not self.comms_up) or (self.area.t - self._last_dispatch_t > self.dispatch_timeout_s)

    def step(self, dt: float) -> None:
        a = self.area
        if not a.energized:
            return
        if self.autonomous and not self._announced and self._last_dispatch_t > -1e8:
            self._announced = True
            self.events.append((a.t, "AUTONOMOUS", "no valid remote dispatch — local control only"))
        if self.synthetic_inertia:
            for c in self._si:
                c.step(a, dt)
        if self.secondary:
            self._lfc.step(a, dt)
        if self.ufls:
            shed = self._ufls.step(a, dt)
            if shed:
                self.actions.append((a.t, "UFLS", shed))

    @property
    def ufls_log(self):
        return self._ufls.shed_log
