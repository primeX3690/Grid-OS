"""Layer 1 — Hardware-in-the-Loop bridge.

GRID-OS edge controllers talk to HIL simulators (Opal-RT OP5700 / RT-LAB,
RTDS RSCAD) through a fixed-step exchange: controller receives measurements
(V, f, P, Q, SoC) and returns setpoints. `HILBridge` is the stable contract;
`LoopbackHIL` wraps the software twin so the same controller code can be
validated pre-hardware. Vendor transports (UDP / Modbus / IEC 61850 GOOSE)
implement `transport_exchange` in site-specific subclasses.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass

from .area import Area


@dataclass
class HILFrame:
    t: float
    measurements: dict[str, float]


class HILBridge(abc.ABC):
    step_s: float = 0.001

    @abc.abstractmethod
    def exchange(self, setpoints: dict[str, float]) -> HILFrame: ...


class LoopbackHIL(HILBridge):
    def __init__(self, area: Area, step_s: float = 0.05):
        self.area, self.step_s = area, step_s

    def exchange(self, setpoints: dict[str, float]) -> HILFrame:
        for k, v in setpoints.items():
            kind, _, name = k.partition(":")
            if kind == "bat":
                next(b for b in self.area.batteries if b.name == name).command(v)
            elif kind == "gen_set":
                next(g for g in self.area.generators if g.name == name).p_set = v
        self.area.step(self.step_s)
        a = self.area
        m = {"f_hz": a.f, "rocof": a.rocof, "load_mw": a.load_mw, "gen_mw": a.generation_mw}
        m.update({f"soc:{b.name}": b.soc for b in a.batteries})
        return HILFrame(a.t, m)


class OpalRTTransport(HILBridge):
    """Placeholder contract for a real Opal-RT link (UDP/Modbus). Implement on site."""

    def exchange(self, setpoints: dict[str, float]) -> HILFrame:
        raise NotImplementedError("Provide site-specific Opal-RT/RTDS transport (see docs/HIL.md)")
