"""IEEE C37.111 COMTRADE configuration/data reader for ASCII and binary records.

Samples are converted to primary engineering units using each CFG channel's
``a``/``b`` scaling and primary/secondary ratio. This parser is intended for
offline HIL replay; validate records against the acquisition vendor's export.
"""
from __future__ import annotations

import csv
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator


@dataclass(frozen=True)
class AnalogChannel:
    index: int
    name: str
    phase: str
    unit: str
    scale: float
    offset: float
    primary: float = 1.0
    secondary: float = 1.0
    ps: str = "P"

    def convert(self, raw: float) -> float:
        value = self.scale * raw + self.offset
        if self.ps.upper() == "S":
            value *= self.primary / self.secondary
        return value


@dataclass(frozen=True)
class DigitalChannel:
    index: int
    name: str
    phase: str


@dataclass(frozen=True)
class COMTRADESample:
    sample_number: int
    timestamp_us: float
    analog: dict[str, float]
    digital: dict[str, bool]

    @property
    def time_s(self) -> float:
        return self.timestamp_us / 1_000_000.0


@dataclass
class COMTRADERecord:
    cfg_path: Path
    dat_path: Path
    station_name: str
    revision: str
    nominal_frequency_hz: float
    analog_channels: tuple[AnalogChannel, ...]
    digital_channels: tuple[DigitalChannel, ...]
    sample_rates: tuple[tuple[float, int], ...]
    file_type: str
    time_multiplier: float

    def iter_samples(self) -> Iterator[COMTRADESample]:
        data = self.dat_path.read_bytes()
        file_type = self.file_type.upper()
        if file_type == "ASCII":
            yield from self._ascii_samples(data.decode("utf-8-sig"))
        elif file_type in ("BINARY", "BINARY32", "FLOAT32"):
            yield from self._binary_samples(data, file_type)
        else:
            raise ValueError(f"unsupported COMTRADE data format: {self.file_type}")

    def replay(self, callback: Callable[[COMTRADESample], object]) -> int:
        """Send each parsed sample to a relay/HIL callback; returns sample count."""
        count = 0
        for sample in self.iter_samples():
            callback(sample)
            count += 1
        return count

    def _sample(self, number: int, timestamp: int, values: list[float], bits: list[bool]) -> COMTRADESample:
        analog = {channel.name: channel.convert(value) for channel, value in zip(self.analog_channels, values)}
        digital = {channel.name: value for channel, value in zip(self.digital_channels, bits)}
        return COMTRADESample(number, timestamp * self.time_multiplier, analog, digital)

    def _ascii_samples(self, text: str) -> Iterator[COMTRADESample]:
        for line_number, row in enumerate(csv.reader(text.splitlines()), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            expected = 2 + len(self.analog_channels) + len(self.digital_channels)
            if len(row) != expected:
                raise ValueError(f"COMTRADE ASCII record {line_number} has {len(row)} fields; expected {expected}")
            try:
                number, timestamp = int(row[0]), int(row[1])
                n_analog = len(self.analog_channels)
                values = [float(v) for v in row[2:2 + n_analog]]
                bits = [bool(int(v)) for v in row[2 + n_analog:]]
            except ValueError as exc:
                raise ValueError(f"invalid numeric value in COMTRADE ASCII record {line_number}") from exc
            yield self._sample(number, timestamp, values, bits)

    def _binary_samples(self, data: bytes, file_type: str) -> Iterator[COMTRADESample]:
        analog_size = 2 if file_type == "BINARY" else 4
        analog_fmt = "h" if file_type == "BINARY" else ("i" if file_type == "BINARY32" else "f")
        digital_words = math.ceil(len(self.digital_channels) / 16)
        record_size = 8 + analog_size * len(self.analog_channels) + 2 * digital_words
        if len(data) % record_size:
            raise ValueError("COMTRADE binary data ends with an incomplete sample record")
        offset = 0
        while offset < len(data):
            number, timestamp = struct.unpack_from("<II", data, offset)
            offset += 8
            values = []
            for _ in self.analog_channels:
                values.append(struct.unpack_from("<" + analog_fmt, data, offset)[0])
                offset += analog_size
            words = []
            for _ in range(digital_words):
                words.append(struct.unpack_from("<H", data, offset)[0])
                offset += 2
            bits = [bool(words[i // 16] & (1 << (i % 16))) for i in range(len(self.digital_channels))]
            yield self._sample(number, timestamp, values, bits)


def load_comtrade(cfg_path: str | Path, dat_path: str | Path | None = None) -> COMTRADERecord:
    """Parse a COMTRADE CFG and its sibling (or explicitly supplied) DAT file."""
    cfg = Path(cfg_path)
    dat = Path(dat_path) if dat_path is not None else cfg.with_suffix(".dat")
    try:
        lines = list(csv.reader(cfg.read_text(encoding="utf-8-sig").splitlines()))
    except OSError as exc:
        raise OSError(f"cannot read COMTRADE configuration: {cfg}") from exc

    def fields(index: int) -> list[str]:
        if index >= len(lines) or not lines[index]:
            raise ValueError(f"COMTRADE CFG missing required line {index + 1}")
        return [v.strip() for v in lines[index]]

    head = fields(0)
    if len(head) < 3:
        raise ValueError("invalid COMTRADE CFG header")
    count = fields(1)
    try:
        analog_count = int(count[1].rstrip("Aa"))
        digital_count = int(count[2].rstrip("Dd")) if len(count) > 2 else 0
    except (ValueError, IndexError) as exc:
        raise ValueError("invalid COMTRADE channel count") from exc
    if analog_count < 0 or digital_count < 0:
        raise ValueError("COMTRADE channel counts must be non-negative")
    idx = 2
    analog_channels = []
    for channel_index in range(analog_count):
        row = fields(idx)
        idx += 1
        if len(row) < 10:
            raise ValueError(f"invalid analog channel definition at line {idx}")
        try:
            primary = float(row[10]) if len(row) > 10 and row[10] else 1.0
            secondary = float(row[11]) if len(row) > 11 and row[11] else 1.0
            analog_channels.append(AnalogChannel(
                channel_index + 1, row[1], row[2], row[4], float(row[5]), float(row[6]),
                primary, secondary, row[12] if len(row) > 12 and row[12] else "P",
            ))
        except ValueError as exc:
            raise ValueError(f"invalid analog channel scaling at line {idx}") from exc
    digital_channels = []
    for channel_index in range(digital_count):
        row = fields(idx)
        idx += 1
        if len(row) < 3:
            raise ValueError(f"invalid digital channel definition at line {idx}")
        digital_channels.append(DigitalChannel(channel_index + 1, row[1], row[2]))
    try:
        nominal = float(fields(idx)[0])
        idx += 1
        rate_count = int(fields(idx)[0])
        idx += 1
        rates = []
        for _ in range(rate_count):
            row = fields(idx)
            rates.append((float(row[0]), int(row[1])))
            idx += 1
        # start time and trigger time precede data format in supported revisions.
        fields(idx)
        idx += 1
        fields(idx)
        idx += 1
        file_type = fields(idx)[0].upper()
        idx += 1
        time_multiplier = float(fields(idx)[0]) if idx < len(lines) and lines[idx] else 1.0
    except (ValueError, IndexError) as exc:
        raise ValueError("invalid COMTRADE CFG sampling metadata") from exc
    if nominal <= 0 or any(rate <= 0 or end_sample < 0 for rate, end_sample in rates) or time_multiplier <= 0:
        raise ValueError("invalid COMTRADE frequency, sample rate or timestamp multiplier")
    if file_type not in ("ASCII", "BINARY", "BINARY32", "FLOAT32"):
        raise ValueError(f"unsupported COMTRADE data format: {file_type}")
    if not dat.is_file():
        raise FileNotFoundError(f"COMTRADE data file not found: {dat}")
    return COMTRADERecord(cfg, dat, head[0], head[2], nominal, tuple(analog_channels), tuple(digital_channels), tuple(rates), file_type, time_multiplier)
