"""Read-only MFM polling through a Modbus/TCP-to-RTU gateway and offline meter replay."""
from __future__ import annotations

import random
import struct
import time
from dataclasses import dataclass, replace
from math import isfinite, sin, tau

from ..adapters.live import LiveFieldAdapter, TcpTransport
from .pal import ModbusAdapter, PointMap, PointSpec, Quality, Sample, _MB_WORDS


@dataclass(frozen=True)
class MeterRegister:
    point: str
    address: int  # zero-based PDU address
    unit: str
    encoding: str = "f32"
    scale: float = 1.0


@dataclass(frozen=True)
class MeterMap:
    model: str
    function: int
    registers: tuple[MeterRegister, ...]
    source: str
    word_order: str = "big"
    site_confirmation_required: bool = False

    def point_map(self) -> PointMap:
        return PointMap([
            PointSpec(r.point, "analog", r.unit, *RANGES[r.unit],
                      bindings={"modbus": {"address": r.address, "type": r.encoding,
                                           "scale": r.scale, "word_order": self.word_order}})
            for r in self.registers
        ])


RANGES = {"kW": (-1e7, 1e7), "kVA": (0, 1e7), "V": (0, 1e6), "Hz": (40, 70), "pf": (-1, 1)}

METER_MAPS = {
    "SCHNEIDER_EM6400": MeterMap("Schneider Conzerv EM6400", 3, (
        MeterRegister("apparent_kva", 3900, "kVA", scale=0.001),
        MeterRegister("active_kw", 3902, "kW", scale=0.001),
    ), "https://ckm-content.se.com/ckmContent/sfc/servlet.shepherd/document/download/0691H00000EGcIOQA1"),
    "ELMEASURE_LG_PLUS_5310": MeterMap("Elmeasure LG+5310", 3, (
        MeterRegister("active_kw", 100, "kW", scale=0.001),
        MeterRegister("power_factor", 116, "pf"),
        MeterRegister("apparent_kva", 124, "kVA", scale=0.001),
        MeterRegister("voltage_ll_v", 132, "V"),
        MeterRegister("frequency_hz", 156, "Hz"),
    ), "https://support.elmeasure.com/portal/en/kb/elmeasure/hardware/lg-series/modbus-register-address"),
    "SECURE_ELITE_440": MeterMap("Secure Elite 440", 3, (
        MeterRegister("voltage_ln_v", 105, "V"),
        MeterRegister("power_factor", 139, "pf"),
        MeterRegister("active_kw", 147, "kW"),
        MeterRegister("apparent_kva", 163, "kVA"),
        MeterRegister("frequency_hz", 171, "Hz"),
    ), "https://www.ultratech.ind.in/downloads/Elite_440_Modbus_Mappings.iir6e3ykpy.pdf"),
    "LT_ER300P": MeterMap("L&T ER300P Modbus variant (reference)", 4, (
        MeterRegister("voltage_ll_v", 0, "V", "u16"),
        MeterRegister("active_kw", 9, "kW", "s16", 0.001),
        MeterRegister("apparent_kva", 11, "kVA", "s16", 0.001),
        MeterRegister("power_factor", 12, "pf", "s16", 0.001),
        MeterRegister("frequency_hz", 13, "Hz", "u16", 0.01),
    ), "https://www.aggsoft.com/modbus-data-logging/larsen-toubro.htm", site_confirmation_required=True),
}


class MfmReader:
    def __init__(self, meter: MeterMap, host: str, port: int = 502, unit: int = 1, *,
                 site_map_confirmed: bool = False, timeout: float = 1.0):
        if meter.site_confirmation_required and not site_map_confirmed:
            raise ValueError("Supply a site-confirmed Modbus model, addressing and scaling")
        polls = [(r.address, _MB_WORDS[r.encoding]) for r in meter.registers]
        self._reader = LiveFieldAdapter(meter.point_map(), TcpTransport(host, port, timeout=timeout), polls,
                                        unit, io_timeout=timeout, read_function=meter.function,
                                        operation_mode="SHADOW_READONLY")

    def poll(self) -> list[Sample]:
        return _with_power_factor(self._reader.poll())

    def health(self) -> dict:
        return self._reader.health()

    def close(self) -> None:
        self._reader.close()


class MfmReplay:
    """Deterministic shifts, process starts and PF variation through the real register decoder."""

    def __init__(self, meter: MeterMap, *, seed: int = 17, sample_minutes: int = 1,
                 start: float | None = None, base_kw: float | None = None):
        if sample_minutes <= 0 or base_kw is not None and (not isfinite(base_kw) or base_kw <= 0):
            raise ValueError("provide a positive replay cadence and load")
        self.meter = meter
        self._decoder = ModbusAdapter(meter.point_map())
        self.rng = random.Random(seed)
        self.minutes = sample_minutes
        self.start = time.time() if start is None else start
        self.base_kw = (16 if meter.site_confirmation_required else 480) if base_kw is None else base_kw
        self.index = 0

    def poll(self) -> list[Sample]:
        minute = self.index * self.minutes
        ts = self.start + minute * 60
        self.index += 1
        local = minute % 1440
        shift = 0.61 + 0.39 * (420 <= local < 1320)
        process_start = 0.23 * (0 <= (local - 450) % 180 < 18)
        pf = 0.92 + 0.035 * sin(tau * minute / 180) + self.rng.uniform(-0.008, 0.008)
        kw = self.base_kw * (shift + process_start + self.rng.uniform(-0.025, 0.025))
        values = {"active_kw": kw, "apparent_kva": kw / pf, "power_factor": pf,
                  "voltage_ll_v": 414 - 3 * shift + self.rng.uniform(-1, 1),
                  "voltage_ln_v": 238 - shift + self.rng.uniform(-0.5, 0.5),
                  "frequency_hz": 50 + self.rng.uniform(-0.07, 0.07)}
        regs = {}
        for r in self.meter.registers:
            raw = values[r.point] / r.scale
            encoding = {"f32": ">f", "s16": ">h", "u16": ">H", "s32": ">i", "u32": ">I"}[r.encoding]
            encoded = struct.pack(encoding, raw if r.encoding == "f32" else round(raw))
            words = list(struct.unpack(">" + "H" * _MB_WORDS[r.encoding], encoded))
            if self.meter.word_order == "little":
                words.reverse()
            regs.update((r.address + i, word) for i, word in enumerate(words))
        return [replace(s, source=f"replay:{self.meter.model}",
                        quality=Quality.SUBSTITUTED if s.quality is Quality.GOOD else s.quality)
                for s in _with_power_factor(self._decoder.decode(regs, ts))]


def _with_power_factor(samples: list[Sample]) -> list[Sample]:
    by_point = {sample.point: sample for sample in samples}
    if "power_factor" in by_point or not {"active_kw", "apparent_kva"} <= by_point.keys():
        return samples
    active, apparent = by_point["active_kw"], by_point["apparent_kva"]
    usable = active.quality is apparent.quality is Quality.GOOD and apparent.value > 0
    pf = float(active.value / apparent.value) if usable else 0.0
    quality = Quality.GOOD if usable and abs(pf) <= 1 else Quality.INVALID
    return [*samples, Sample("power_factor", pf, quality, apparent.ts, apparent.source)]
