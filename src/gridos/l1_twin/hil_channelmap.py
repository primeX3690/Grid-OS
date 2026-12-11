"""Opal-RT / RTDS analog-output channel map (16-channel D/A card: OP5330 / GTAO class, 12- or 16-bit) and the signal chain behind it.

CH01-CH04  phase voltages Va, Vb, Vc and neutral at the core-substation bus (instantaneous, 50 Hz waveform from the bus phasor)
CH05-CH08  line currents Ia, Ib, Ic (+ residual In) of the monitored line for transient loop-back (instantaneous)
CH09-CH12  generator rotor angle delta and speed deviation d_omega: (G1 delta, G1 d_omega, G2 delta, G2 d_omega)
CH13-CH16  auxiliary analog outputs for protection-relay monitoring: Zone-1 pick-up, Zone-2 pick-up, trip command, OEL active (0 / 1 pu -> 0 / 5 V)
Scaling: engineering value = volts / v_range x full scale. Full scales default to +-1.5 pu of the peak phase voltage (500 kV class), +-25 kA peak current (fault
currents), +-pi rotor angle, +-0.05 pu speed. `v_range` is the card's output range (+-10 V assumed): confirm against the datasheet of the card actually fitted.
`DacDriver.encode` gives volts and integer codes (clipping flagged, never silent); `decode` is the inverse, so loop-back tests can bound the quantisation error.
`ChannelMapBridge` adapts any `HILBridge` frame (the GOSH UDP channel list) to this card.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import math
from dataclasses import dataclass, field

import numpy as np

from .hil import HILBridge, HILFrame


@dataclass(frozen=True)
class Channel:
    index: int                 # 1-based CH number
    name: str
    unit: str
    full_scale: float          # engineering value at +v_range
    group: str


def default_channels(kv_ll: float = 500.0, i_fs_ka: float = 25.0) -> list[Channel]:
    v_fs = 1.5 * kv_ll * 1e3 / math.sqrt(3) * math.sqrt(2)           # V peak at 1.5 pu
    ch = [Channel(1, "Va", "V", v_fs, "voltage"), Channel(2, "Vb", "V", v_fs, "voltage"), Channel(3, "Vc", "V", v_fs, "voltage"), Channel(4, "Vn", "V", v_fs * 0.2, "voltage"),
          Channel(5, "Ia", "A", i_fs_ka * 1e3, "current"), Channel(6, "Ib", "A", i_fs_ka * 1e3, "current"), Channel(7, "Ic", "A", i_fs_ka * 1e3, "current"),
          Channel(8, "In", "A", i_fs_ka * 1e3 * 0.5, "current"),
          Channel(9, "G1_delta", "rad", math.pi, "machine"), Channel(10, "G1_dw", "pu", 0.05, "machine"), Channel(11, "G2_delta", "rad", math.pi, "machine"),
          Channel(12, "G2_dw", "pu", 0.05, "machine"),
          Channel(13, "relay_z1", "pu", 1.0, "relay"), Channel(14, "relay_z2", "pu", 1.0, "relay"), Channel(15, "relay_trip", "pu", 1.0, "relay"), Channel(16, "oel_active", "pu", 1.0, "relay")]
    return ch


@dataclass(frozen=True)
class IOProfile:
    """Analog-output configuration of an I/O module. Locked to +-10 V / 16-bit over the 20 V span as specified; `verified` is False until someone has compared the numbers with the
    datasheet of the card that is actually fitted (they are the parameter set supplied for this project, not read from Opal-RT documentation)."""
    module: str
    bits: int = 16
    v_range: float = 10.0
    channels: int = 16
    verified: bool = False

    @property
    def span_v(self) -> float:
        return 2 * self.v_range

    @property
    def lsb_v(self) -> float:
        return self.span_v / 2 ** self.bits


PROFILES = {"OP5330": IOProfile("OP5330"), "OP5340": IOProfile("OP5340"), "GTAO": IOProfile("GTAO", 16, 10.0, 16)}


@dataclass
class SatStats:
    count: int = 0
    run: int = 0                  # current consecutive saturated samples
    longest_run: int = 0
    max_overshoot: float = 0.0    # worst |value| / full scale beyond the rail (1.0 = exactly at the rail)
    first_sample: int | None = None


@dataclass
class DacDriver:
    channels: list[Channel] = field(default_factory=default_channels)
    bits: int = 16
    v_range: float = 10.0
    clipped: dict = field(default_factory=dict)             # name -> count of samples that hit the rail
    sat: dict = field(default_factory=dict)                 # name -> SatStats (saturation tracking)
    n_samples: int = 0

    @classmethod
    def from_profile(cls, name: str = "OP5330", kv_ll: float = 500.0, i_fs_ka: float = 25.0) -> "DacDriver":
        pr = PROFILES[name]
        return cls(default_channels(kv_ll, i_fs_ka), pr.bits, pr.v_range)

    def __post_init__(self):
        assert self.bits in (12, 16) and len(self.channels) == 16 and [c.index for c in self.channels] == list(range(1, 17))
        self.by_name = {c.name: c for c in self.channels}

    @property
    def lsb_v(self) -> float:
        return 2 * self.v_range / (2 ** self.bits)

    def saturation_report(self) -> dict:
        """Per channel that ever saturated: samples, share of all samples, longest consecutive run, worst overshoot of the rail, first sample index."""
        n = max(self.n_samples, 1)
        return {k: {"samples": v.count, "share": round(v.count / n, 5), "longest_run": v.longest_run, "max_overshoot_x_rail": round(v.max_overshoot, 3), "first_sample": v.first_sample}
                for k, v in self.sat.items() if v.count}

    def lsb_eng(self, name: str) -> float:
        return self.lsb_v / self.v_range * self.by_name[name].full_scale

    def encode(self, values: dict[str, float]) -> dict[int, tuple[float, int]]:
        """{name: engineering value} -> {CH: (volts after quantisation, two's-complement integer code)}. Missing channels output 0 V."""
        out = {}
        half = 2 ** (self.bits - 1)
        self.n_samples += 1
        for c in self.channels:
            x = float(values.get(c.name, 0.0))
            v = x / c.full_scale * self.v_range
            st = self.sat.setdefault(c.name, SatStats())
            if abs(v) > self.v_range:
                self.clipped[c.name] = self.clipped.get(c.name, 0) + 1
                st.count += 1; st.run += 1; st.longest_run = max(st.longest_run, st.run)
                st.max_overshoot = max(st.max_overshoot, abs(v) / self.v_range)
                if st.first_sample is None:
                    st.first_sample = self.n_samples - 1
                v = math.copysign(self.v_range, v)
            else:
                st.run = 0
            code = int(round(v / self.v_range * (half - 1)))
            code = max(-half, min(half - 1, code))
            out[c.index] = (code / (half - 1) * self.v_range, code)
        return out

    def decode(self, codes: dict[int, tuple[float, int]]) -> dict[str, float]:
        half = 2 ** (self.bits - 1)
        return {c.name: codes[c.index][1] / (half - 1) * c.full_scale for c in self.channels}

    def table(self) -> list[dict]:
        return [{"channel": f"CH{c.index:02d}", "signal": c.name, "unit": c.unit, "group": c.group, "full_scale_at_+Vrange": c.full_scale, "lsb": self.lsb_eng(c.name)} for c in self.channels]


def three_phase_instant(t: float, v_bus_pu: complex, i_line_pu: complex, kv_ll: float, i_base_a: float, f_hz: float = None) -> dict[str, float]:
    """Instantaneous phase voltages/currents from the positive-sequence phasors (pu) of the bus voltage and the line current at time t."""
    f_hz = nominal_frequency() if f_hz is None else f_hz
    w = 2 * math.pi * f_hz
    vpk = abs(v_bus_pu) * kv_ll * 1e3 / math.sqrt(3) * math.sqrt(2)
    ipk = abs(i_line_pu) * i_base_a * math.sqrt(2)
    pv, pi_ = np.angle(v_bus_pu), np.angle(i_line_pu)
    out = {}
    for ph, sh in (("a", 0.0), ("b", -2 * math.pi / 3), ("c", 2 * math.pi / 3)):
        out[f"V{ph}"] = vpk * math.cos(w * t + pv + sh)
        out[f"I{ph}"] = ipk * math.cos(w * t + pi_ + sh)
    out["Vn"], out["In"] = 0.0, 0.0
    return out


def machine_and_relay_signals(g1: tuple[float, float] = (0.0, 0.0), g2: tuple[float, float] = (0.0, 0.0), z1: bool = False, z2: bool = False, trip: bool = False,
                              oel: bool = False) -> dict[str, float]:
    return {"G1_delta": g1[0], "G1_dw": g1[1], "G2_delta": g2[0], "G2_dw": g2[1], "relay_z1": float(z1), "relay_z2": float(z2), "relay_trip": float(trip), "oel_active": float(oel)}


class ChannelMapBridge(HILBridge):
    """Wrap a HILBridge: every exchange also produces the DAC codes for the 16 analog outputs. `signals(frame) -> {channel name: value}` builds them."""

    def __init__(self, inner: HILBridge, signals, driver: DacDriver | None = None):
        self.inner, self.signals, self.driver = inner, signals, driver or DacDriver()
        self.step_s = inner.step_s
        self.last_codes: dict = {}

    def exchange(self, setpoints: dict[str, float]) -> HILFrame:
        fr = self.inner.exchange(setpoints)
        self.last_codes = self.driver.encode(self.signals(fr))
        return fr
