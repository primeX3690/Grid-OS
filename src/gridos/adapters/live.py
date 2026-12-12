"""LiveFieldAdapter: real TCP / UDP / serial sockets to RTUs, PLCs, meters, inverters. Modbus-TCP is implemented end to end (framer in Rust when built);
other protocols plug in as ``Protocol`` classes without touching callers. Every network fault is contained: poll() returns [] and
schedules a jittered reconnect instead of raising into the control loop."""
from __future__ import annotations

import socket
import struct
import time

from .. import native_bridge as nb
from ..config import OperationMode, operation_status
from ..l1_twin.interlock import OperationInterlock
from ..l1_twin.pal import Command, ModbusAdapter, PointMap, Quality, Sample
from .base import FieldAdapter
from .resilient import MonotonicClock, ReconnectPolicy


class TransportError(Exception):
    pass


class Transport:
    def open(self) -> None: ...
    def send(self, b: bytes) -> None: ...
    def recv(self, n: int, timeout: float) -> bytes: ...
    def close(self) -> None: ...


class TcpTransport(Transport):
    def __init__(self, host: str, port: int, ssl_context=None, timeout: float = 2.0):
        self.host, self.port, self.ctx, self.timeout, self.s = host, port, ssl_context, timeout, None

    def open(self):
        try:
            s = socket.create_connection((self.host, self.port), self.timeout)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.s = self.ctx.wrap_socket(s, server_hostname=self.host) if self.ctx else s
        except OSError as e:
            raise TransportError(str(e)) from e

    def send(self, b):
        try:
            self.s.sendall(b)
        except (OSError, AttributeError) as e:
            raise TransportError(str(e)) from e

    def recv(self, n, timeout):
        try:
            self.s.settimeout(timeout)
            d = self.s.recv(n)
        except (OSError, AttributeError) as e:
            raise TransportError(str(e)) from e
        if not d:
            raise TransportError("connection closed by peer")
        return d

    def close(self):
        try:
            if self.s:
                self.s.close()
        except OSError:
            pass
        self.s = None


class UdpTransport(Transport):
    def __init__(self, host: str, port: int):
        self.addr, self.s = (host, port), None

    def open(self):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, b):
        try:
            self.s.sendto(b, self.addr)
        except (OSError, AttributeError) as e:
            raise TransportError(str(e)) from e

    def recv(self, n, timeout):
        try:
            self.s.settimeout(timeout)
            return self.s.recvfrom(n)[0]
        except (OSError, AttributeError) as e:
            raise TransportError(str(e)) from e

    def close(self):
        if self.s:
            self.s.close()
        self.s = None


class SerialTransport(Transport):
    """RS-485/RS-232 via pyserial (optional dependency); MQTT is likewise an optional plug-in transport (paho-mqtt) and is not bundled."""

    def __init__(self, port: str, baud: int = 9600, timeout: float = 1.0):
        self.port, self.baud, self.timeout, self.s = port, baud, timeout, None

    def open(self):
        try:
            import serial
            self.s = serial.Serial(self.port, self.baud, timeout=self.timeout)
        except Exception as e:                           # ImportError or SerialException
            raise TransportError(str(e)) from e

    def send(self, b):
        try:
            self.s.write(b)
        except Exception as e:
            raise TransportError(str(e)) from e

    def recv(self, n, timeout):
        self.s.timeout = timeout
        d = self.s.read(n)
        if not d:
            raise TransportError("serial timeout")
        return d

    def close(self):
        if self.s:
            self.s.close()
        self.s = None


class LiveFieldAdapter(FieldAdapter):
    kind = "live"

    def __init__(self, pmap: PointMap, transport: Transport, polls: list, unit: int = 1, policy: ReconnectPolicy | None = None,
                 clock: MonotonicClock | None = None, io_timeout: float = 1.0, sleep=None, *,
                 operation_mode: OperationMode | None = None, read_function: int = 3):
        if read_function not in (3, 4):
            raise ValueError("Modbus telemetry supports function 3 or 4")
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self._read_function = read_function
        self.pmap, self.t, self.polls, self.unit = pmap, transport, polls, unit
        self.mb = ModbusAdapter(pmap, unit)
        self.policy, self.clock, self.io_timeout = policy or ReconnectPolicy(), clock or MonotonicClock(), io_timeout
        self.connected, self.attempt, self.next_try, self.tid = False, 0, 0.0, 0
        self.errors, self.last_error, self.cycles, self.last_ok_ts = 0, "", 0, 0.0
        self._buf = b""

    def _connect(self, now: float) -> bool:
        if now < self.next_try:
            return False
        try:
            self.t.open()
            self.connected, self.attempt, self._buf = True, 0, b""
            return True
        except TransportError as e:
            self._fail(now, e)
            return False

    def _fail(self, now: float, e: Exception) -> None:
        self.connected = False
        self.errors += 1
        self.last_error = str(e)
        self.attempt += 1
        self.next_try = now + self.policy.delay(self.attempt)
        try:
            self.t.close()
        except Exception:
            pass

    def _txn(self, fc: int, data: bytes):
        if fc not in (3, 4):
            self._interlock.check("modbus", f"function_{fc}", f"unit:{self.unit}")
        self.tid = (self.tid + 1) & 0xFFFF
        self.t.send(nb.modbus_encode(self.tid, self.unit, fc, data))
        deadline = time.monotonic() + self.io_timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TransportError("response timeout")
            self._buf += self.t.recv(512, left)
            try:
                frames, used = nb.modbus_decode_frames(self._buf)
            except ValueError as e:
                raise TransportError(f"framing: {e}") from e
            self._buf = self._buf[used:]
            for tid, unit, rfc, body in frames:
                if tid == self.tid and unit == self.unit:
                    if rfc not in (fc, fc | 0x80):
                        raise TransportError("unexpected response function")
                    return rfc, body

    def poll(self) -> list[Sample]:
        now = self.clock.now()
        if not self.connected and not self._connect(now):
            return []
        regs: dict = {}
        try:
            for start, count in self.polls:
                rfc, body = self._txn(self._read_function, struct.pack(">HH", start, count))
                try:
                    vals = nb.modbus_registers(rfc, body)
                except ValueError as e:
                    raise TransportError(str(e)) from e
                if len(vals) != count:
                    raise TransportError("short register block")
                regs.update({start + i: v for i, v in enumerate(vals)})
        except TransportError as e:
            self._fail(now, e)
            return []
        self.cycles += 1
        self.last_ok_ts = now
        return self.mb.decode(regs, now)

    def write(self, cmd: Command) -> None:
        self._interlock.check("modbus", "write", cmd.point, cmd.value, ts=cmd.ts, impact=cmd.simulated_impact)
        if not self.connected and not self._connect(self.clock.now()):
            raise TransportError("not connected")
        spec = self.pmap.points[cmd.point]
        try:
            for addr, val in self.mb.encode_command(spec, cmd.value).items():
                rfc, body = self._txn(6, struct.pack(">HH", addr, val))
                if rfc & 0x80:
                    raise TransportError(f"device rejected write (exception {body[0] if body else 0})")
        except TransportError as e:
            self._fail(self.clock.now(), e)
            raise

    def health(self) -> dict:
        return {"kind": self.kind, "connected": self.connected, "errors": self.errors, "last_error": self.last_error, "cycles": self.cycles,
                "last_ok_ts": self.last_ok_ts, "retry_attempt": self.attempt, **operation_status(self._interlock.operation_mode)}

    def close(self) -> None:
        self.t.close()
        self.connected = False


class SimulationAdapter(FieldAdapter):
    """Same interface, values from the simulator: ``source(t) -> {point: value}`` (e.g. a closure over ``gridos.sim`` scenario state)."""
    kind = "sim"

    def __init__(self, pmap: PointMap, source, clock: MonotonicClock | None = None):
        self.pmap, self.source, self.clock, self.written = pmap, source, clock or MonotonicClock(), []

    def poll(self) -> list[Sample]:
        ts = self.clock.now()
        vals = self.source(ts)
        out = []
        for pid, spec in self.pmap.points.items():
            if pid in vals:
                v = vals[pid]
                bad = spec.kind == "analog" and not (spec.lo <= float(v) <= spec.hi)
                out.append(Sample(pid, v, Quality.INVALID if bad else Quality.GOOD, ts, "sim"))
        return out

    def write(self, cmd: Command) -> None:
        self.written.append(cmd)

    def health(self) -> dict:
        return {"kind": self.kind, "connected": True, "errors": 0}
