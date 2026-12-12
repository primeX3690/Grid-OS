"""Layer 1 — hardware interface layer: PMU stream and smart-inverter drivers.

PMU: a codec for the IEEE C37.118.2 (2011) frame layout — CFG-2 configuration frame and DATA frame with polar
IEEE-754 phasors, float frequency / ROCOF, float analogs, digital words, CRC-CCITT (init 0xFFFF, poly 0x1021).
``PmuDriver`` turns incoming frames into ``Measurement`` objects for the ``TelemetryHub``; ``frames_from_buffer``
splits a TCP byte stream into frames.  The layout follows the standard as I know it; it has been round-trip and
CRC-vector tested but **not** checked against a commercial PMU or the standard's conformance suite (see docs/SPEC_TRACE.md).

Smart inverter: ``SmartInverterDriver`` writes limit / power-factor / connect set-points through a register backend.
The register map is *SunSpec-style* (a configurable table), **not** a certified SunSpec Modbus implementation; the
in-memory backend simulates a device (with a limit ramp) for tests, the Modbus backend imports pymodbus lazily.
"""
from __future__ import annotations

import abc
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Callable

from .telemetry import Measurement, TelemetryDriver

SYNC_DATA, SYNC_CFG2, SYNC_CMD = b"\xAA\x02", b"\xAA\x32", b"\xAA\x42"
FORMAT_ALL_FLOAT_POLAR = 0x000F


class PmuError(Exception):
    pass


def crc_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    crc = init
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


@dataclass
class PmuConfig:
    station: str = "GRIDOS-PMU"
    idcode: int = 1
    phasors: tuple = ("VA", "IA")                   # channel names (polar float)
    analogs: tuple = ()
    digitals: int = 0                               # number of 16-bit digital words
    fnom: int = 50
    time_base: int = 1_000_000
    data_rate: int = 50                             # frames per second
    cfgcnt: int = 0
    phasor_kinds: tuple = ()                        # 0 voltage / 1 current per phasor (default: V for names starting 'V')


@dataclass
class PmuData:
    idcode: int
    soc: int
    fracsec: int
    time_quality: int
    stat: int
    phasors: list                                   # [(magnitude, angle_rad)]
    freq_hz: float
    rocof_hz_s: float
    analogs: list = field(default_factory=list)
    digitals: list = field(default_factory=list)

    def time(self, time_base: int) -> float:
        return self.soc + self.fracsec / time_base


def _name16(s: str) -> bytes:
    return s.encode("ascii", "replace")[:16].ljust(16, b" ")


def _finish(buf: bytearray) -> bytes:
    struct.pack_into(">H", buf, 2, len(buf) + 2)
    return bytes(buf) + struct.pack(">H", crc_ccitt(bytes(buf)))


def encode_config(cfg: PmuConfig, soc: int = 0, fracsec: int = 0) -> bytes:
    kinds = cfg.phasor_kinds or tuple(0 if n.upper().startswith("V") else 1 for n in cfg.phasors)
    b = bytearray(SYNC_CFG2 + b"\x00\x00" + struct.pack(">HII", cfg.idcode, soc, fracsec))
    b += struct.pack(">IH", cfg.time_base & 0xFFFFFF, 1)
    b += _name16(cfg.station) + struct.pack(">HHHHH", cfg.idcode, FORMAT_ALL_FLOAT_POLAR, len(cfg.phasors), len(cfg.analogs), cfg.digitals)
    for n in cfg.phasors + cfg.analogs:
        b += _name16(n)
    for i in range(cfg.digitals * 16):
        b += _name16(f"D{i}")
    for k in kinds:
        b += struct.pack(">BBH", k, 0, 1)            # PHUNIT: type + 24-bit scale (1; unused for float data)
    for _ in cfg.analogs:
        b += struct.pack(">I", 1)
    for _ in range(cfg.digitals):
        b += struct.pack(">HH", 0, 0xFFFF)
    b += struct.pack(">HH", 1 if cfg.fnom == 50 else 0, cfg.cfgcnt)
    b += struct.pack(">H", cfg.data_rate)
    return _finish(b)


def _check(frame: bytes, sync: bytes) -> None:
    if len(frame) < 16 or frame[:2] != sync:
        raise PmuError("bad sync")
    size = struct.unpack_from(">H", frame, 2)[0]
    if size != len(frame):
        raise PmuError(f"frame size {size} != {len(frame)}")
    if crc_ccitt(frame[:-2]) != struct.unpack(">H", frame[-2:])[0]:
        raise PmuError("CRC mismatch")


def decode_config(frame: bytes) -> PmuConfig:
    _check(frame, SYNC_CFG2)
    o = 14
    tb, npmu = struct.unpack_from(">IH", frame, o); o += 6
    if npmu != 1:
        raise PmuError("only single-PMU configurations are supported")
    stn = frame[o:o + 16].decode("ascii").strip(); o += 16
    idc, fmt, ph, an, dg = struct.unpack_from(">HHHHH", frame, o); o += 10
    if fmt != FORMAT_ALL_FLOAT_POLAR:
        raise PmuError(f"unsupported FORMAT 0x{fmt:04X}")
    names = []
    for _ in range(ph + an):
        names.append(frame[o:o + 16].decode("ascii").strip()); o += 16
    o += 16 * 16 * dg
    kinds = []
    for _ in range(ph):
        kinds.append(frame[o]); o += 4
    o += 4 * an + 4 * dg
    fn, cc = struct.unpack_from(">HH", frame, o); o += 4
    rate = struct.unpack_from(">H", frame, o)[0]
    return PmuConfig(stn, idc, tuple(names[:ph]), tuple(names[ph:]), dg, 50 if fn & 1 else 60, tb, rate, cc, tuple(kinds))


def encode_data(cfg: PmuConfig, soc: int, fracsec: int, phasors: list, freq_hz: float, rocof: float, analogs: list | None = None,
                digitals: list | None = None, stat: int = 0, time_quality: int = 0) -> bytes:
    if len(phasors) != len(cfg.phasors):
        raise PmuError("phasor count mismatch")
    b = bytearray(SYNC_DATA + b"\x00\x00" + struct.pack(">HI", cfg.idcode, soc))
    b += struct.pack(">I", ((time_quality & 0x0F) << 24) | (fracsec & 0xFFFFFF))
    b += struct.pack(">H", stat)
    for mag, ang in phasors:
        b += struct.pack(">ff", mag, ang)
    b += struct.pack(">ff", freq_hz, rocof)
    for a in (analogs or [0.0] * len(cfg.analogs)):
        b += struct.pack(">f", a)
    for d in (digitals or [0] * cfg.digitals):
        b += struct.pack(">H", d)
    return _finish(b)


def decode_data(cfg: PmuConfig, frame: bytes) -> PmuData:
    _check(frame, SYNC_DATA)
    idc, soc = struct.unpack_from(">HI", frame, 4)
    fr = struct.unpack_from(">I", frame, 10)[0]
    stat = struct.unpack_from(">H", frame, 14)[0]
    o = 16
    ph = []
    for _ in cfg.phasors:
        ph.append(struct.unpack_from(">ff", frame, o)); o += 8
    f, r = struct.unpack_from(">ff", frame, o); o += 8
    an = []
    for _ in cfg.analogs:
        an.append(struct.unpack_from(">f", frame, o)[0]); o += 4
    dg = []
    for _ in range(cfg.digitals):
        dg.append(struct.unpack_from(">H", frame, o)[0]); o += 2
    if o + 2 != len(frame):
        raise PmuError("data frame does not match configuration")
    return PmuData(idc, soc, fr & 0xFFFFFF, (fr >> 24) & 0x0F, stat, ph, float(f), float(r), an, dg)


def frames_from_buffer(buf: bytearray) -> list[bytes]:
    """Pop complete frames from a TCP byte stream (resynchronises on 0xAA after garbage)."""
    out = []
    while True:
        i = buf.find(b"\xAA")
        if i < 0:
            buf.clear(); break
        if i:
            del buf[:i]
        if len(buf) < 4:
            break
        size = struct.unpack_from(">H", buf, 2)[0]
        if size < 16 or size > 65535:
            del buf[:1]; continue
        if len(buf) < size:
            break
        frame = bytes(buf[:size])
        if crc_ccitt(frame[:-2]) != struct.unpack(">H", frame[-2:])[0]:
            del buf[:1]; continue
        out.append(frame); del buf[:size]
    return out


class PmuDriver(TelemetryDriver):
    """Telemetry driver over any frame source: ``source()`` returns the bytes received since the last call."""

    def __init__(self, cfg: PmuConfig, source: Callable[[], bytes]):
        self.cfg, self.source, self._buf = cfg, source, bytearray()
        self.bad_frames = 0

    def read(self) -> list[Measurement]:
        self._buf += self.source()
        out: list[Measurement] = []
        for fr in frames_from_buffer(self._buf):
            try:
                if fr[:2] != SYNC_DATA:
                    continue
                d = decode_data(self.cfg, fr)
            except PmuError:
                self.bad_frames += 1
                continue
            ts = d.time(self.cfg.time_base)
            q = "good" if d.stat >> 14 == 0 and d.time_quality == 0 else "questionable"
            base = f"pmu/{self.cfg.station}"
            for name, (m, a) in zip(self.cfg.phasors, d.phasors):
                out += [Measurement(f"{base}/{name}_mag", m, ts, q), Measurement(f"{base}/{name}_ang", a, ts, q)]
            out += [Measurement(f"{base}/freq", d.freq_hz, ts, q), Measurement(f"{base}/rocof", d.rocof_hz_s, ts, q)]
        return out


class PmuStream:
    """Builds data frames from state-vector samples at the configured rate (digital twin -> PMU wire format)."""

    def __init__(self, cfg: PmuConfig):
        self.cfg = cfg

    def frame(self, t: float, phasors: list, f: float, rocof: float, time_quality: int = 0) -> bytes:
        soc = int(math.floor(t))
        fr = int(round((t - soc) * self.cfg.time_base))
        return encode_data(self.cfg, soc, fr, phasors, f, rocof, time_quality=time_quality)


# ============================================================================ smart inverter
REGISTER_MAP = {                                    # name -> (address, scale, signed)   SunSpec-style, configurable
    "WMaxLimPct": (0, 0.1, False),                  # active-power limit, % of rating
    "WMaxLim_Ena": (1, 1.0, False),
    "OutPFSet": (2, 0.001, True),                   # power factor set-point (+ lagging / - leading)
    "Conn": (3, 1.0, False),                        # 1 connected, 0 disconnected
    "W": (10, 1.0, True),                           # measured AC power, W / 10 (see scale)
    "Hz": (11, 0.01, False),
}


class RegisterBackend(abc.ABC):
    @abc.abstractmethod
    def read(self, addr: int) -> int: ...

    @abc.abstractmethod
    def write(self, addr: int, value: int) -> None: ...


class MemoryRegisterBank(RegisterBackend):
    """Simulated inverter: output follows the limit with a ramp (``tick``), measured power is readable."""

    def __init__(self, rating_w: float = 100_000.0, available_w: float = 100_000.0, ramp_pct_s: float = 50.0,
                 reg_map: dict | None = None):
        self.map = reg_map or REGISTER_MAP
        self.r: dict[int, int] = {self.map["WMaxLimPct"][0]: 1000, self.map["WMaxLim_Ena"][0]: 0, self.map["Conn"][0]: 1,
                                  self.map["OutPFSet"][0]: 1000}
        self.rating, self.available, self.ramp, self.out_pct = rating_w, available_w, ramp_pct_s, 100.0
        self.writes: list = []

    def read(self, addr: int) -> int:
        return self.r.get(addr, 0)

    def write(self, addr: int, value: int) -> None:
        self.r[addr] = value & 0xFFFF
        self.writes.append((time.time(), addr, value))

    def tick(self, dt: float) -> None:
        m = self.map
        lim = (self.r[m["WMaxLimPct"][0]] * m["WMaxLimPct"][1]) if self.r[m["WMaxLim_Ena"][0]] else 100.0
        target = min(lim, 100.0 * self.available / self.rating) if self.r[m["Conn"][0]] else 0.0
        step = self.ramp * dt
        self.out_pct += max(-step, min(step, target - self.out_pct))
        w = self.rating * self.out_pct / 100.0
        self.r[m["W"][0]] = int(round(w / 10.0)) & 0xFFFF
        self.r[m["Hz"][0]] = 5000


class ModbusRegisterBackend(RegisterBackend):
    def __init__(self, host: str, port: int = 502, unit: int = 1, *, operation_mode=None):
        from .interlock import OperationInterlock
        try:
            from pymodbus.client import ModbusTcpClient  # type: ignore
        except ImportError as e:
            raise RuntimeError("pip install gridos[field] for pymodbus") from e
        self.c, self.unit = ModbusTcpClient(host, port=port), unit
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        # pymodbus renamed the addressing keyword in newer releases.
        from inspect import signature
        parameters = signature(self.c.read_holding_registers).parameters
        self._addressing = {"device_id" if "device_id" in parameters else "slave": self.unit}
        self.c.connect()

    def read(self, addr: int) -> int:
        rr = self.c.read_holding_registers(addr, count=1, **self._addressing)
        if rr.isError():
            raise IOError(str(rr))
        return int(rr.registers[0])

    def write(self, addr: int, value: int) -> None:
        self._interlock.check("pymodbus", "write_register", f"unit:{self.unit}/register:{addr}", value)
        r = self.c.write_register(addr, value & 0xFFFF, **self._addressing)
        if r.isError():
            raise IOError(str(r))


class SmartInverterDriver(TelemetryDriver):
    def __init__(self, name: str, backend: RegisterBackend, rating_w: float, reg_map: dict | None = None):
        self.name, self.b, self.rating, self.map = name, backend, rating_w, reg_map or REGISTER_MAP

    def _enc(self, field_: str, value: float) -> int:
        addr, scale, signed = self.map[field_]
        return int(round(value / scale)) & 0xFFFF

    def _dec(self, field_: str) -> float:
        addr, scale, signed = self.map[field_]
        v = self.b.read(addr)
        if signed and v >= 0x8000:
            v -= 0x10000
        return v * scale

    def set_power_limit_pct(self, pct: float) -> None:
        pct = min(max(pct, 0.0), 100.0)
        self.b.write(self.map["WMaxLimPct"][0], self._enc("WMaxLimPct", pct))
        self.b.write(self.map["WMaxLim_Ena"][0], 1)

    def clear_limit(self) -> None:
        self.b.write(self.map["WMaxLim_Ena"][0], 0)

    def set_power_factor(self, pf: float) -> None:
        if not -1.0 <= pf <= 1.0 or pf == 0:
            raise ValueError("power factor out of range")
        self.b.write(self.map["OutPFSet"][0], self._enc("OutPFSet", pf))

    def connect(self, on: bool) -> None:
        self.b.write(self.map["Conn"][0], 1 if on else 0)

    def limit_to_mw(self, mw: float) -> None:
        self.set_power_limit_pct(100.0 * mw * 1e6 / self.rating)

    def read(self) -> list[Measurement]:
        t = time.time()
        return [Measurement(f"inv/{self.name}/W", self._dec("W") * 10.0, t),
                Measurement(f"inv/{self.name}/WMaxLimPct", self._dec("WMaxLimPct"), t),
                Measurement(f"inv/{self.name}/Hz", self._dec("Hz"), t)]

    def write(self, point: str, value: float) -> None:
        key = point.split("/")[-1]
        if key == "WMaxLimPct":
            self.set_power_limit_pct(value)
        elif key == "OutPFSet":
            self.set_power_factor(value)
        elif key == "Conn":
            self.connect(bool(value))
        else:
            raise KeyError(point)


# ============================================================================ command frames and a TCP PMU session
CMD_OFF, CMD_ON, CMD_SEND_HDR, CMD_SEND_CFG1, CMD_SEND_CFG2 = 1, 2, 3, 4, 5


def encode_command(idcode: int, cmd: int, soc: int = 0, fracsec: int = 0) -> bytes:
    b = bytearray(SYNC_CMD + b"\x00\x00" + struct.pack(">HII", idcode, soc, fracsec) + struct.pack(">H", cmd))
    return _finish(b)


def decode_command(frame: bytes) -> tuple[int, int]:
    _check(frame, SYNC_CMD)
    return struct.unpack_from(">H", frame, 4)[0], struct.unpack_from(">H", frame, 14)[0]


class PmuTcpServer:
    """A PMU/PDC-side TCP endpoint: answers 'send CFG-2', starts/stops the data stream on 'turn on/off', and streams ``source()`` frames at
    ``rate`` Hz in randomly sized chunks (so receivers meet fragmented and coalesced frames).  ``corrupt_every`` flips a bit in every Nth frame."""

    def __init__(self, cfg: PmuConfig, source: Callable[[float], tuple], host: str = "127.0.0.1", port: int = 0, rate: float | None = None,
                 corrupt_every: int = 0, chunk_seed: int = 0):
        import random
        import socket
        import threading
        self._socket, self._threading = socket, threading
        self.cfg, self.source = cfg, source
        self.rate = rate or float(cfg.data_rate)
        self.corrupt_every, self.rng = corrupt_every, random.Random(chunk_seed)
        self.sock = socket.socket(); self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port)); self.sock.listen(4)
        self.host, self.port = self.sock.getsockname()
        self._stop = threading.Event()
        self.frames_sent = 0
        self.stream = PmuStream(cfg)
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        try:
            self._socket.create_connection((self.host, self.port), timeout=0.5).close()
        except OSError:
            pass
        self.sock.close()

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            if self._stop.is_set():
                c.close(); return
            self._threading.Thread(target=self._session, args=(c,), daemon=True).start()

    def _session(self, c) -> None:
        streaming = self._threading.Event()
        buf = bytearray()
        c.settimeout(0.005)
        t0 = time.time()
        k = 0
        next_t = time.time()
        try:
            while not self._stop.is_set():
                try:
                    data = c.recv(256)
                    if not data:
                        return
                    buf += data
                except TimeoutError:
                    pass
                except OSError:
                    return
                for fr in frames_from_buffer(buf):
                    try:
                        _, cmd = decode_command(fr)
                    except PmuError:
                        continue
                    if cmd == CMD_SEND_CFG2:
                        c.sendall(encode_config(self.cfg, int(time.time()), 0))
                    elif cmd == CMD_ON:
                        streaming.set()
                    elif cmd == CMD_OFF:
                        streaming.clear()
                while streaming.is_set() and time.time() >= next_t:
                    t = t0 + k / self.rate
                    ph, f, ro = self.source(k / self.rate)
                    fr = bytearray(self.stream.frame(t, ph, f, ro))
                    k += 1
                    if self.corrupt_every and k % self.corrupt_every == 0:
                        fr[20] ^= 0x10
                    self.frames_sent += 1
                    i = 0
                    while i < len(fr):                         # random-sized chunks: fragmentation on the wire
                        n = self.rng.randint(1, 17)
                        c.sendall(bytes(fr[i:i + n])); i += n
                    next_t += 1.0 / self.rate
        except OSError:
            pass
        finally:
            c.close()


class PmuTcpClient:
    """PDC-side client: request CFG-2, decode it, turn the stream on, then ``read()`` measurements through ``PmuDriver``."""

    def __init__(self, host: str, port: int, idcode: int = 1, timeout: float = 2.0):
        import socket
        self.s = socket.create_connection((host, port), timeout=timeout)
        self.s.settimeout(0.05)
        self.idcode = idcode
        self.cfg: PmuConfig | None = None
        self.driver: PmuDriver | None = None
        self._buf = bytearray()

    def _pull(self) -> bytes:
        try:
            return self.s.recv(4096)
        except (TimeoutError, OSError):
            return b""

    def handshake(self, timeout: float = 2.0) -> PmuConfig:
        self.s.sendall(encode_command(self.idcode, CMD_SEND_CFG2))
        end = time.time() + timeout
        while time.time() < end:
            self._buf += self._pull()
            for fr in frames_from_buffer(self._buf):
                if fr[:2] == SYNC_CFG2:
                    self.cfg = decode_config(fr)
                    self.driver = PmuDriver(self.cfg, self._pull)
                    self.s.sendall(encode_command(self.idcode, CMD_ON))
                    return self.cfg
        raise PmuError("no configuration frame received")

    def read(self, duration_s: float = 0.5) -> list:
        out, end = [], time.time() + duration_s
        while time.time() < end:
            out += self.driver.read()
        return out

    def close(self) -> None:
        try:
            self.s.sendall(encode_command(self.idcode, CMD_OFF))
        except OSError:
            pass
        self.s.close()
