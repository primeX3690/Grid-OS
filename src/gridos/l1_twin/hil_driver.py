"""Driver-level abstraction for the 16-channel analog output chain (Opal-RT OP5330/OP5340, RTDS GTAO): I/O blocks, backends, watchdog and fixed-step loop.

    signals -> [VoltageBlock | CurrentBlock | MachineBlock | RelayBlock] -> IOMap (CH01..CH16) -> AnalogOutputDriver (+-10 V, 16-bit, saturation tracking, watchdog)
                                                                                                    -> AnalogBackend (loopback | UDP | file | vendor callback)
Everything above the backend is hardware independent and tested. The backends that talk to a real card are the part that cannot be exercised without the hardware:
  * `UdpBackend` speaks the project's own frame (magic GOAO, version, sequence, bits, 16 x int16 codes, CRC32) to a gateway you run on the target (a model that reads the UDP
    stream and writes the DAC block); write that receiver for your RT-LAB / RSCAD model against the frame in `frame_format()`.
  * `CallbackBackend(write_volts)` adapts a vendor API: pass any callable taking 16 volts (e.g. a wrapper around the RT-LAB Python API's signal write, or a shared-memory write).
    No vendor function is called by name here, because none could be verified against a license-controlled SDK.
Safety: on a backend error, a watchdog timeout or `safe_state()`, the outputs go to `hold` (last value) or `zero`; the policy is configurable and the event is counted and logged.
`FixedStepLoop` runs a source at a fixed period with drift compensation, counts overruns, and can pin the process (CPU affinity, SCHED_FIFO) when the OS allows it — silently
skipped otherwise. For bare-metal deployment use a PREEMPT_RT kernel, isolate cores (`isolcpus`), and set `[hil]` in configs/gridos.toml.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import abc
import csv
import os
import socket
from gridos.config import OperationMode
from gridos.l1_twin.interlock import OperationBlocked, OperationInterlock
import struct
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass

from .hil_channelmap import DacDriver, IOProfile, PROFILES, default_channels

MAGIC = b"GOAO"
_HDR = struct.Struct("!4sBIB")                # magic, version, sequence, bits
VERSION = 1


def frame_format() -> str:
    return "GOAO | version u8 | sequence u32 | bits u8 | 16 x int16 (two's complement DAC code, CH01..CH16) | CRC32 u32 over everything before it (network byte order)"


def pack_frame(seq: int, bits: int, codes: list[int]) -> bytes:
    if len(codes) != 16:
        raise ValueError("16 channels expected")
    body = _HDR.pack(MAGIC, VERSION, seq & 0xFFFFFFFF, bits) + struct.pack("!16h", *codes)
    return body + struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)


def unpack_frame(data: bytes) -> tuple[int, int, list[int]]:
    if len(data) != _HDR.size + 32 + 4:
        raise ValueError("bad frame length")
    body, crc = data[:-4], struct.unpack("!I", data[-4:])[0]
    if zlib.crc32(body) & 0xFFFFFFFF != crc:
        raise ValueError("bad CRC")
    magic, ver, seq, bits = _HDR.unpack(body[:_HDR.size])
    if magic != MAGIC or ver != VERSION:
        raise ValueError("bad magic/version")
    return seq, bits, list(struct.unpack("!16h", body[_HDR.size:]))


class BackendError(Exception):
    pass


class AnalogBackend(abc.ABC):
    @abc.abstractmethod
    def write(self, seq: int, bits: int, codes: list[int], volts: list[float]) -> None: ...

    def close(self) -> None:
        pass


class LoopbackBackend(AnalogBackend):
    """Keeps the last `keep` frames in memory (tests, dry runs)."""

    def __init__(self, keep: int = 100_000):
        self.frames: deque = deque(maxlen=keep)

    def write(self, seq, bits, codes, volts):
        self.frames.append((seq, list(codes), list(volts)))


class FileBackend(AnalogBackend):
    def __init__(self, path: str):
        self._f = open(path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(["seq"] + [f"CH{i:02d}_V" for i in range(1, 17)])

    def write(self, seq, bits, codes, volts):
        self._w.writerow([seq] + [f"{v:.6f}" for v in volts])

    def close(self):
        self._f.close()


class UdpBackend(AnalogBackend):
    def __init__(self, host: str, port: int, timeout_s: float = 0.2, *,
                 operation_mode: OperationMode | None = None):
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout_s)

    def write(self, seq, bits, codes, volts):
        try:
            self._interlock.check("hil_udp", "analog_output", str(self.addr), volts)
            self.sock.sendto(pack_frame(seq, bits, codes), self.addr)
        except (OSError, OperationBlocked) as e:
            raise BackendError(str(e)) from e

    def close(self):
        self.sock.close()


class CallbackBackend(AnalogBackend):
    def __init__(self, write_volts, *, operation_mode: OperationMode | None = None):
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self.fn = write_volts

    def write(self, seq, bits, codes, volts):
        try:
            self._interlock.check("hil_callback", "analog_output", "analog_channels", volts)
            self.fn(list(volts))
        except Exception as e:                                           # noqa: BLE001 — a vendor SDK can raise anything
            raise BackendError(str(e)) from e


# ---- I/O blocks -------------------------------------------------------------------------------------------------------------------------------------------------------------
class IOBlock:
    channels: tuple = ()

    def signals(self, **kw) -> dict:
        raise NotImplementedError


class VoltageBlock(IOBlock):
    """CH01-CH04: Va, Vb, Vc, Vn (instantaneous, from the bus phasor)."""
    channels = ("Va", "Vb", "Vc", "Vn")

    def __init__(self, kv_ll: float = 500.0, f_hz: float = None):
        f_hz = nominal_frequency() if f_hz is None else f_hz
        self.kv_ll, self.f = kv_ll, f_hz

    def signals(self, t: float, v_pu: complex, **_) -> dict:
        from .hil_channelmap import three_phase_instant
        w = three_phase_instant(t, v_pu, 0j, self.kv_ll, 1.0, self.f)
        return {k: w[k] for k in self.channels}


class CurrentBlock(IOBlock):
    """CH05-CH08: Ia, Ib, Ic, In of the monitored line (instantaneous)."""
    channels = ("Ia", "Ib", "Ic", "In")

    def __init__(self, kv_ll: float = 500.0, base_mva: float = 100.0, f_hz: float = None):
        f_hz = nominal_frequency() if f_hz is None else f_hz
        import math
        self.kv_ll, self.f, self.i_base = kv_ll, f_hz, base_mva * 1e6 / (math.sqrt(3) * kv_ll * 1e3)

    def signals(self, t: float, i_pu: complex, **_) -> dict:
        from .hil_channelmap import three_phase_instant
        w = three_phase_instant(t, 1 + 0j, i_pu, self.kv_ll, self.i_base, self.f)
        return {k: w[k] for k in self.channels}


class MachineBlock(IOBlock):
    """CH09-CH12: rotor angle (rad, wrapped to +-pi) and speed deviation (pu) of two machines."""
    channels = ("G1_delta", "G1_dw", "G2_delta", "G2_dw")

    @staticmethod
    def wrap(a: float) -> float:
        import math
        return (a + math.pi) % (2 * math.pi) - math.pi

    def signals(self, g1: tuple = (0.0, 0.0), g2: tuple = (0.0, 0.0), **_) -> dict:
        return {"G1_delta": self.wrap(g1[0]), "G1_dw": g1[1], "G2_delta": self.wrap(g2[0]), "G2_dw": g2[1]}


class RelayBlock(IOBlock):
    """CH13-CH16: Zone-1 pick-up, Zone-2 pick-up, trip, OEL active as 0/1 logic levels."""
    channels = ("relay_z1", "relay_z2", "relay_trip", "oel_active")

    def signals(self, z1: bool = False, z2: bool = False, trip: bool = False, oel: bool = False, **_) -> dict:
        return {"relay_z1": float(z1), "relay_z2": float(z2), "relay_trip": float(trip), "oel_active": float(oel)}


class IOMap:
    """The four blocks in CH order; checks at construction that they cover CH01-CH16 exactly once and match the channel table."""

    def __init__(self, voltage: VoltageBlock | None = None, current: CurrentBlock | None = None, machine: MachineBlock | None = None, relay: RelayBlock | None = None):
        self.v, self.i, self.m, self.r = voltage or VoltageBlock(), current or CurrentBlock(), machine or MachineBlock(), relay or RelayBlock()
        names = [n for b in (self.v, self.i, self.m, self.r) for n in b.channels]
        table = [c.name for c in default_channels()]
        if names != table:
            raise ValueError(f"I/O blocks do not match the channel table: {names} != {table}")

    def frame(self, t: float, v_pu: complex, i_pu: complex, g1=(0.0, 0.0), g2=(0.0, 0.0), z1=False, z2=False, trip=False, oel=False) -> dict:
        return {**self.v.signals(t=t, v_pu=v_pu), **self.i.signals(t=t, i_pu=i_pu), **self.m.signals(g1=g1, g2=g2), **self.r.signals(z1=z1, z2=z2, trip=trip, oel=oel)}


# ---- driver -------------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class DriverStats:
    frames: int = 0
    backend_errors: int = 0
    safe_state_entries: int = 0
    watchdog_trips: int = 0
    last_error: str = ""


class AnalogOutputDriver:
    def __init__(self, backend: AnalogBackend, profile: str | IOProfile = "OP5330", kv_ll: float = 500.0, i_fs_ka: float = 25.0, fail_policy: str = "hold",
                 max_consecutive_errors: int = 3, watchdog_s: float | None = None, clock=time.monotonic):
        pr = PROFILES[profile] if isinstance(profile, str) else profile
        if fail_policy not in ("hold", "zero"):
            raise ValueError("fail_policy must be hold or zero")
        self.profile, self.backend, self.policy = pr, backend, fail_policy
        self.dac = DacDriver(default_channels(kv_ll, i_fs_ka), pr.bits, pr.v_range)
        self.max_err, self.wd, self.clock = max_consecutive_errors, watchdog_s, clock
        self.stats, self.seq, self._err_run, self._last_ok = DriverStats(), 0, 0, clock()
        self._last_codes = {i: (0.0, 0) for i in range(1, 17)}
        self.safe = False

    def check_watchdog(self) -> bool:
        """Call periodically from a supervisor thread: if no frame was written for `watchdog_s`, force the safe state."""
        if self.wd is not None and not self.safe and self.clock() - self._last_ok > self.wd:
            self.stats.watchdog_trips += 1
            self.safe_state("watchdog")
            return True
        return False

    def safe_state(self, why: str = "requested") -> None:
        self.safe = True
        self.stats.safe_state_entries += 1
        self.stats.last_error = why
        codes = self._last_codes if self.policy == "hold" else {i: (0.0, 0) for i in range(1, 17)}
        self._push(codes, force=True)

    def _push(self, codes: dict, force: bool = False) -> bool:
        vs = [codes[i][0] for i in range(1, 17)]
        cs = [codes[i][1] for i in range(1, 17)]
        try:
            self.backend.write(self.seq, self.profile.bits, cs, vs)
        except BackendError as e:
            self.stats.backend_errors += 1
            self.stats.last_error = str(e)
            self._err_run += 1
            if not force and self._err_run >= self.max_err and not self.safe:
                self.safe = True
                self.stats.safe_state_entries += 1
            return False
        self._err_run = 0
        self.seq += 1
        return True

    def update(self, values: dict[str, float]) -> bool:
        """Encode (saturating at +-v_range, tracked), write one frame; False if the frame did not reach the backend or the driver is in the safe state."""
        if self.safe:
            return False
        codes = self.dac.encode(values)
        ok = self._push(codes)
        if ok:
            self._last_codes = codes
            self._last_ok = self.clock()
            self.stats.frames += 1
        return ok

    def reset(self) -> None:
        self.safe, self._err_run, self._last_ok = False, 0, self.clock()

    def close(self) -> None:
        self.backend.close()


# ---- fixed-step loop ------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class LoopStats:
    steps: int = 0
    overruns: int = 0
    max_lateness_s: float = 0.0
    pinned: bool = False


class FixedStepLoop:
    def __init__(self, step_s: float, source, sink, cpu: int | None = None, fifo_priority: int | None = None, sleep=time.sleep, clock=time.perf_counter):
        self.step, self.source, self.sink, self.cpu, self.prio, self.sleep, self.clock = step_s, source, sink, cpu, fifo_priority, sleep, clock
        self.stats = LoopStats()
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def _pin(self) -> None:
        try:
            if self.cpu is not None and hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, {self.cpu}); self.stats.pinned = True
            if self.prio is not None and hasattr(os, "sched_setscheduler"):
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(self.prio)); self.stats.pinned = True
        except (OSError, PermissionError):
            self.stats.pinned = False                          # not permitted here: run unpinned, the loop still works

    def run(self, n_steps: int | None = None) -> LoopStats:
        self._pin()
        t0 = self.clock()
        k = 0
        while not self._stop.is_set() and (n_steps is None or k < n_steps):
            due = t0 + k * self.step
            now = self.clock()
            if now < due:
                self.sleep(due - now)
            else:
                late = now - due
                self.stats.max_lateness_s = max(self.stats.max_lateness_s, late)
                if late > self.step:
                    self.stats.overruns += 1                    # skip no steps (the sink is told the real step index), but count the overrun
            self.sink(k, self.source(k, k * self.step))
            k += 1
            self.stats.steps = k
        return self.stats


def replay_comtrade(record, relay_callback) -> int:
    """Replay parsed COMTRADE samples to a relay/HIL callback in recorded order.

    The callback receives each ``COMTRADESample`` (timestamp, analog and digital
    engineering values), leaving relay-specific channel assignment to the caller.
    """
    return record.replay(relay_callback)
