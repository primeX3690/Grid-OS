"""Read-only Modbus TCP and RS485 RTU polling, with offline meter replay."""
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


RANGES = {"kW": (-1e7, 1e7), "kVA": (0, 1e7), "V": (0, 1e6), "Hz": (40, 70), "pf": (-1, 1),
          "A": (0, 1e6), "kWh": (0, 1e14), "kVAh": (0, 1e14)}


def _phases(volts, amps, encoding="f32") -> tuple[MeterRegister, ...]:
    return tuple(MeterRegister(f"{quantity}_{phase}", address, unit, encoding)
                 for quantity, unit, addresses in (("voltage_ln_v", "V", volts), ("current_a", "A", amps))
                 for phase, address in zip("ryb", addresses))


def _poll_blocks(meter: MeterMap) -> list[tuple[int, int]]:
    blocks: list[tuple[int, int]] = []
    for address, count in sorted((r.address, _MB_WORDS[r.encoding]) for r in meter.registers):
        if blocks:
            start, width = blocks[-1]
            end = max(start + width, address + count)
            if address <= start + width and end - start <= 125:
                blocks[-1] = (start, end - start)
                continue
        blocks.append((address, count))
    return blocks

METER_MAPS = {
    "SCHNEIDER_EM6400": MeterMap("Schneider Conzerv EM6400", 3, (
        MeterRegister("apparent_kva", 3900, "kVA", scale=0.001),
        MeterRegister("active_kw", 3902, "kW", scale=0.001),
        MeterRegister("power_factor", 3906, "pf"),
        MeterRegister("frequency_hz", 3914, "Hz"),
        MeterRegister("import_kwh", 3960, "kWh", scale=0.001),
        MeterRegister("import_kvah", 3958, "kVAh", scale=0.001),
        *_phases((3926, 3940, 3954), (3928, 3942, 3956)),
    ), "https://www.se.com/us/en/faqs/FA276938/", word_order="little"),
    "ELMEASURE_LG_PLUS_5310": MeterMap("Elmeasure LG+5310", 3, (
        MeterRegister("active_kw", 100, "kW", scale=0.001),
        MeterRegister("power_factor", 116, "pf"),
        MeterRegister("apparent_kva", 124, "kVA", scale=0.001),
        MeterRegister("voltage_ll_v", 132, "V"),
        MeterRegister("frequency_hz", 156, "Hz"),
        MeterRegister("import_kwh", 158, "kWh", scale=0.001),
        MeterRegister("import_kvah", 160, "kVAh", scale=0.001),
        *_phases((142, 144, 146), (150, 152, 154)),
    ), "https://support.elmeasure.com/portal/en/kb/elmeasure/hardware/lg-series/modbus-register-address"),
    "SECURE_ELITE_440": MeterMap("Secure Elite 440", 3, (
        MeterRegister("voltage_ln_v", 105, "V"),
        MeterRegister("power_factor", 139, "pf"),
        MeterRegister("active_kw", 147, "kW"),
        MeterRegister("apparent_kva", 163, "kVA"),
        MeterRegister("frequency_hz", 171, "Hz"),
        MeterRegister("import_kwh", 199, "kWh"),
        MeterRegister("import_kvah", 215, "kVAh"),
        *_phases((99, 101, 103), (113, 115, 117)),
    ), "https://www.ultratech.ind.in/downloads/Elite_440_Modbus_Mappings.iir6e3ykpy.pdf"),
    "LT_ER300P": MeterMap("L&T ER300P Modbus variant (reference)", 4, (
        MeterRegister("voltage_ll_v", 0, "V", "u16"),
        MeterRegister("active_kw", 9, "kW", "s16", 0.001),
        MeterRegister("apparent_kva", 11, "kVA", "s16", 0.001),
        MeterRegister("power_factor", 12, "pf", "s16", 0.001),
        MeterRegister("frequency_hz", 13, "Hz", "u16", 0.01),
        MeterRegister("import_kwh", 22, "kWh", "u32", 0.001),
        *_phases((3, 4, 5), (6, 7, 8), "u16"),
    ), "https://www.aggsoft.com/modbus-data-logging/larsen-toubro.htm", site_confirmation_required=True),
}


class MfmReader:
    def __init__(self, meter: MeterMap, host: str, port: int = 502, unit: int = 1, *,
                 site_map_confirmed: bool = False, timeout: float = 1.0):
        if meter.site_confirmation_required and not site_map_confirmed:
            raise ValueError("Supply a site-confirmed Modbus model, addressing and scaling")
        polls = _poll_blocks(meter)
        self._reader = LiveFieldAdapter(meter.point_map(), TcpTransport(host, port, timeout=timeout), polls,
                                        unit, io_timeout=timeout, read_function=meter.function,
                                        operation_mode="SHADOW_READONLY")

    def poll(self) -> list[Sample]:
        return _with_power_factor(self._reader.poll())

    def health(self) -> dict:
        return self._reader.health()

    def close(self) -> None:
        self._reader.close()


def _rtu_crc(data: bytes) -> bytes:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    return struct.pack("<H", crc)


class MfmRtuReader:
    """An RTU master that emits only unicast register read requests."""

    def __init__(self, meter: MeterMap, port: str, unit: int = 1, *, baudrate: int = 9600,
                 parity: str = "E", stopbits: int = 1, timeout: float = 0.85,
                 site_map_confirmed: bool = False, serial_factory=None):
        if meter.site_confirmation_required and not site_map_confirmed:
            raise ValueError("Supply a site-confirmed Modbus model, addressing and scaling")
        if not 1 <= unit <= 247 or meter.function not in (3, 4):
            raise ValueError("RTU requires a unicast unit and Modbus function 3 or 4")
        if not isfinite(timeout) or timeout <= 0 or baudrate <= 0 or parity not in ("N", "E", "O") or stopbits not in (1, 2):
            raise ValueError("invalid RTU line settings")
        self._factory = serial_factory
        self._settings = dict(port=port, baudrate=baudrate, parity=parity, stopbits=stopbits,
                              timeout=timeout, write_timeout=timeout)
        self._gap = 0.00175 if baudrate > 19200 else 3.5 * (9 + (parity != "N") + stopbits) / baudrate
        self._decoder = ModbusAdapter(meter.point_map(), unit)
        self._unit, self._function, self._blocks = unit, meter.function, _poll_blocks(meter)
        self._port = None
        self._last_error = ""
        self._next_try = 0.0

    def _read_block(self, start: int, count: int, deadline: float) -> tuple[int, ...]:
        serial_port = self._port
        time.sleep(self._gap)
        request = struct.pack(">BBHH", self._unit, self._function, start, count)
        frame = request + _rtu_crc(request)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("RTU poll deadline exceeded")
        serial_port.write_timeout = remaining
        if serial_port.write(frame) != len(frame):
            raise OSError("short RTU request")
        serial_port.timeout = max(0, deadline - time.monotonic())
        header = serial_port.read(3)
        if len(header) != 3 or header[0] != self._unit or header[1] != self._function or header[2] != count * 2:
            raise OSError("missing or unmatched RTU register response")
        serial_port.timeout = max(0, deadline - time.monotonic())
        tail = serial_port.read(count * 2 + 2)
        if len(tail) != count * 2 + 2 or _rtu_crc(header + tail[:-2]) != tail[-2:]:
            raise OSError("incomplete or bad-CRC RTU register response")
        return struct.unpack(f">{count}H", tail[:-2])

    def poll(self) -> list[Sample]:
        started = time.monotonic()
        if started < self._next_try:
            return []
        try:
            if self._port is None:
                if self._factory is None:
                    try:
                        from serial import Serial
                    except ImportError as exc:
                        raise RuntimeError("Install gridos[field] for RS485 serial polling") from exc
                    self._factory = Serial
                self._port = self._factory(**self._settings)
            self._port.reset_input_buffer()
            registers = {}
            for start, count in self._blocks:
                values = self._read_block(start, count, started + self._settings["timeout"])
                registers.update((start + i, register) for i, register in enumerate(values))
            self._last_error = ""
            return _with_power_factor(self._decoder.decode(registers, time.time()))
        except OSError as exc:
            self._last_error = str(exc)
            self._next_try = time.monotonic() + 1
            self.close()
            return []

    def health(self) -> dict:
        return {"connected": self._port is not None, "last_error": self._last_error, "kind": "modbus_rtu"}

    def close(self) -> None:
        if self._port is not None:
            port, self._port = self._port, None
            port.close()


class MfmReplay:
    """Deterministic shifts, process starts and PF variation through the real register decoder."""

    def __init__(self, meter: MeterMap, *, seed: int = 17, sample_minutes: int = 1,
                 sample_seconds: float | None = None, start: float | None = None, base_kw: float | None = None):
        if sample_minutes <= 0 or base_kw is not None and (not isfinite(base_kw) or base_kw <= 0):
            raise ValueError("provide a positive replay cadence and load")
        self.meter = meter
        self._decoder = ModbusAdapter(meter.point_map())
        self.rng = random.Random(seed)
        self.seconds = sample_minutes * 60 if sample_seconds is None else sample_seconds
        if not isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("provide a positive replay cadence")
        self.start = time.time() if start is None else start
        self.base_kw = (16 if meter.site_confirmation_required else 480) if base_kw is None else base_kw
        self.index = 0
        self.kwh = self.kvah = 0.0

    def poll(self) -> list[Sample]:
        minute = self.index * self.seconds / 60
        ts = self.start + minute * 60
        self.index += 1
        local = minute % 1440
        shift = 0.61 + 0.39 * (420 <= local < 1320)
        process_start = 0.23 * (0 <= (local - 450) % 180 < 18)
        pf = 0.92 + 0.035 * sin(tau * minute / 180) + self.rng.uniform(-0.008, 0.008)
        kw = self.base_kw * (shift + process_start + self.rng.uniform(-0.025, 0.025))
        self.kwh += kw * self.seconds / 3600
        self.kvah += kw / pf * self.seconds / 3600
        values = {"active_kw": kw, "apparent_kva": kw / pf, "power_factor": pf,
                  "voltage_ll_v": 414 - 3 * shift + self.rng.uniform(-1, 1),
                  "voltage_ln_v": 238 - shift + self.rng.uniform(-0.5, 0.5),
                  "frequency_hz": 50 + self.rng.uniform(-0.07, 0.07),
                  "import_kwh": self.kwh, "import_kvah": self.kvah}
        for phase in "ryb":
            voltage = values["voltage_ln_v"] + self.rng.uniform(-1, 1)
            values[f"voltage_ln_v_{phase}"] = voltage
            values[f"current_a_{phase}"] = kw * 1000 / (3 * pf * voltage) * self.rng.uniform(0.95, 1.05)
        regs = {}
        for r in self.meter.registers:
            raw = values[r.point] / r.scale
            encoding = {"f32": ">f", "s16": ">h", "u16": ">H", "s32": ">i", "u32": ">I"}[r.encoding]
            encoded = struct.pack(encoding, raw if r.encoding == "f32" else round(raw))
            words = list(struct.unpack(">" + "H" * _MB_WORDS[r.encoding], encoded))
            if self.meter.word_order == "little":
                words.reverse()
            regs.update((r.address + i, word) for i, word in enumerate(words))
        samples = [replace(s, source=f"replay:{self.meter.model}",
                        quality=Quality.SUBSTITUTED if s.quality is Quality.GOOD else s.quality)
                for s in _with_power_factor(self._decoder.decode(regs, ts))]
        if not any(s.point == "import_kvah" for s in samples):
            samples.append(Sample("import_kvah", self.kvah, Quality.SUBSTITUTED, ts, f"replay:{self.meter.model}"))
        return samples


def _with_power_factor(samples: list[Sample]) -> list[Sample]:
    by_point = {sample.point: sample for sample in samples}
    if "power_factor" in by_point or not {"active_kw", "apparent_kva"} <= by_point.keys():
        return samples
    active, apparent = by_point["active_kw"], by_point["apparent_kva"]
    usable = active.quality is apparent.quality is Quality.GOOD and apparent.value > 0
    pf = float(active.value / apparent.value) if usable else 0.0
    quality = Quality.GOOD if usable and abs(pf) <= 1 else Quality.INVALID
    return [*samples, Sample("power_factor", pf, quality, apparent.ts, apparent.source)]
