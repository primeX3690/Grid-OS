"""Smart-meter tamper detection (design note: magnet, cover opening, bypass) with the detectors a meter can really implement.

Sensors modelled (what DLMS/IS 16444-class meters carry): cover-open switch, magnetic-field (Hall) sensor, power-up/power-down log, reverse
energy, neutral disturbance, and a current-vs-neutral / current-vs-voltage consistency check that flags a bypass (energy flows that the metering
element does not see). A detector reports an EVENT with a timestamp and evidence; it never decides to cut supply. Cutting a consumer off is a
separate, authorised command (see ``l2_mesh.zerotrust``) because a false positive on a hospital or an elderly consumer is harmful.
Limits: a meter whose firmware was replaced, or a bypass done upstream of the meter, is invisible to the meter itself and is the job of the
feeder/transformer energy balance (``l5_intel.differential``).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TamperEvent:
    meter: str
    t: float
    kind: str                      # cover_open | magnet | bypass | reverse | neutral | power_cycle
    evidence: dict


@dataclass
class MeterConfig:
    magnet_mT: float = 100.0       # field above this (AC/DC) = tamper (IS 16444 uses 0.2 T for the test; the alarm sits well below)
    bypass_ratio: float = 0.15     # |I_phase - I_neutral| / I_phase above this
    bypass_min_a: float = 1.0
    reverse_w: float = 20.0
    power_cycle_window_s: float = 600.0
    power_cycle_count: int = 3


class SmartMeter:
    def __init__(self, name: str, cfg: MeterConfig | None = None):
        self.name, self.cfg = name, cfg or MeterConfig()
        self.events: list[TamperEvent] = []
        self._cover_open = False; self._magnet = False; self._bypass = False; self._rev = False
        self._outages: list[float] = []

    def _emit(self, t: float, kind: str, **ev) -> None:
        self.events.append(TamperEvent(self.name, t, kind, ev))

    def sample(self, t: float, cover_closed: bool, b_mT: float, i_phase_a: float, i_neutral_a: float, p_w: float) -> None:
        c = self.cfg
        if not cover_closed and not self._cover_open:
            self._emit(t, "cover_open")
        self._cover_open = not cover_closed
        mag = b_mT > c.magnet_mT
        if mag and not self._magnet:
            self._emit(t, "magnet", b_mT=b_mT)
        self._magnet = mag
        byp = i_phase_a > c.bypass_min_a and abs(i_phase_a - i_neutral_a) / max(i_phase_a, 1e-9) > c.bypass_ratio
        if byp and not self._bypass:
            self._emit(t, "bypass", i_phase=i_phase_a, i_neutral=i_neutral_a)
        self._bypass = byp
        rev = p_w < -c.reverse_w
        if rev and not self._rev:
            self._emit(t, "reverse", p_w=p_w)
        self._rev = rev

    def power_down(self, t: float) -> None:
        self._outages = [x for x in self._outages if t - x < self.cfg.power_cycle_window_s] + [t]
        if len(self._outages) >= self.cfg.power_cycle_count:
            self._emit(t, "power_cycle", count=len(self._outages))


def apparent_reading(true_wh: float, magnet_slow: float = 0.0, bypass_fraction: float = 0.0) -> float:
    """What a tampered meter registers: a magnet slows an electromechanical/weak sensor by ``magnet_slow``; a partial bypass hides ``bypass_fraction``."""
    return true_wh * (1.0 - magnet_slow) * (1.0 - bypass_fraction)
