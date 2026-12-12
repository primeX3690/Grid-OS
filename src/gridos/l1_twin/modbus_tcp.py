"""Modbus/TCP over real sockets (MBAP framing; functions 0x03, 0x04, 0x06, 0x10; exception responses).

A small server (thread per connection, backed by any register dict or ``MemoryRegisterBank``) and a client.  ``ModbusTcpBackend``
plugs the client into ``pmu.SmartInverterDriver`` / ``sunspec.SunSpecInverter`` so inverter set-points travel over a real TCP
connection in tests, without the optional pymodbus package.
"""
from __future__ import annotations

import socket
import struct
import threading

from gridos.config import OperationMode
from gridos.l1_twin.interlock import OperationBlocked, OperationInterlock
from .pmu import MemoryRegisterBank, RegisterBackend


class ModbusError(Exception):
    pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return buf


class ModbusTcpServer:
    def __init__(self, regs, host: str = "127.0.0.1", port: int = 0, unit: int = 1, n_regs: int = 65536, tick=None, *,
                 operation_mode: OperationMode | None = None):
        """``regs``: a dict addr->value, or an object with .read(addr)/.write(addr, value) (MemoryRegisterBank)."""
        self.regs, self.unit, self.n_regs, self.tick = regs, unit, n_regs, tick
        self._interlock = None if type(regs) in (dict, MemoryRegisterBank) else OperationInterlock.for_deployment(operation_mode)
        self.sock = socket.socket(); self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port)); self.sock.listen(8)
        self.host, self.port = self.sock.getsockname()
        self._stop = threading.Event()
        self.requests = 0
        self._t = threading.Thread(target=self._accept, daemon=True)
        self._lock = threading.Lock()

    def start(self) -> "ModbusTcpServer":
        self._t.start(); return self

    def close(self) -> None:
        self._stop.set()
        try:
            socket.create_connection((self.host, self.port), timeout=0.5).close()
        except OSError:
            pass
        self.sock.close()

    def _rd(self, a: int) -> int:
        return self.regs.read(a) if hasattr(self.regs, "read") else int(self.regs.get(a, 0))

    def _wr(self, a: int, v: int) -> None:
        if self._interlock is not None:
            self._interlock.check("modbus_server", "write", f"unit:{self.unit}/register:{a}", v)
        if hasattr(self.regs, "write"):
            self.regs.write(a, v)
        else:
            self.regs[a] = v & 0xFFFF

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            if self._stop.is_set():
                c.close(); return
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c: socket.socket) -> None:
        try:
            while True:
                hdr = _recv_exact(c, 7)
                tid, pid, length, unit = struct.unpack(">HHHB", hdr)
                pdu = _recv_exact(c, length - 1)
                with self._lock:
                    self.requests += 1
                    resp = self._handle(pdu) if pid == 0 and unit in (self.unit, 0xFF) else None
                if resp is None:
                    continue
                c.sendall(struct.pack(">HHHB", tid, 0, len(resp) + 1, unit) + resp)
        except (ConnectionError, OSError):
            pass
        finally:
            c.close()

    def _exc(self, fc: int, code: int) -> bytes:
        return bytes([fc | 0x80, code])

    def _handle(self, pdu: bytes) -> bytes:
        fc = pdu[0]
        try:
            if fc in (3, 4):
                addr, cnt = struct.unpack(">HH", pdu[1:5])
                if not 1 <= cnt <= 125:
                    return self._exc(fc, 3)
                if addr + cnt > self.n_regs:
                    return self._exc(fc, 2)
                vals = [self._rd(addr + i) & 0xFFFF for i in range(cnt)]
                return bytes([fc, 2 * cnt]) + b"".join(struct.pack(">H", v) for v in vals)
            if fc == 6:
                addr, val = struct.unpack(">HH", pdu[1:5])
                if addr >= self.n_regs:
                    return self._exc(fc, 2)
                self._wr(addr, val)
                return pdu[:5]
            if fc == 16:
                addr, cnt, bc = struct.unpack(">HHB", pdu[1:6])
                if not 1 <= cnt <= 123 or bc != 2 * cnt or len(pdu) != 6 + bc:
                    return self._exc(fc, 3)
                if addr + cnt > self.n_regs:
                    return self._exc(fc, 2)
                for i in range(cnt):
                    self._wr(addr + i, struct.unpack(">H", pdu[6 + 2 * i:8 + 2 * i])[0])
                return struct.pack(">BHH", fc, addr, cnt)
            return self._exc(fc, 1)
        except struct.error:
            return self._exc(fc, 3)
        except OperationBlocked:
            return self._exc(fc, 1)


class ModbusTcpClient:
    def __init__(self, host: str, port: int = 502, unit: int = 1, timeout: float = 2.0, *,
                 operation_mode: OperationMode | None = None):
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self.s = socket.create_connection((host, port), timeout=timeout)
        self.unit, self._tid = unit, 0

    def close(self) -> None:
        self.s.close()

    def _txn(self, pdu: bytes) -> bytes:
        if pdu[0] not in (3, 4):
            address = int.from_bytes(pdu[1:3], "big")
            self._interlock.check("modbus_tcp", f"function_{pdu[0]}", f"unit:{self.unit}/register:{address}", pdu[3:].hex())
        self._tid = (self._tid + 1) & 0xFFFF
        self.s.sendall(struct.pack(">HHHB", self._tid, 0, len(pdu) + 1, self.unit) + pdu)
        tid, pid, length, unit = struct.unpack(">HHHB", _recv_exact(self.s, 7))
        body = _recv_exact(self.s, length - 1)
        if tid != self._tid:
            raise ModbusError("transaction id mismatch")
        if body[0] & 0x80:
            raise ModbusError(f"exception {body[1]} for function {body[0] & 0x7F}")
        return body

    def read_holding(self, addr: int, count: int = 1) -> list[int]:
        b = self._txn(struct.pack(">BHH", 3, addr, count))
        return [struct.unpack(">H", b[2 + 2 * i:4 + 2 * i])[0] for i in range(b[1] // 2)]

    def write_single(self, addr: int, value: int) -> None:
        self._txn(struct.pack(">BHH", 6, addr, value & 0xFFFF))

    def write_multiple(self, addr: int, values: list[int]) -> None:
        self._txn(struct.pack(">BHHB", 16, addr, len(values), 2 * len(values)) + b"".join(struct.pack(">H", v & 0xFFFF) for v in values))


class ModbusTcpBackend(RegisterBackend):
    def __init__(self, host: str, port: int = 502, unit: int = 1, *,
                 operation_mode: OperationMode | None = None):
        self.c = ModbusTcpClient(host, port, unit, operation_mode=operation_mode)

    def read(self, addr: int) -> int:
        return self.c.read_holding(addr, 1)[0]

    def write(self, addr: int, value: int) -> None:
        self.c.write_single(addr, value)

    def read_block(self, addr: int, count: int) -> list[int]:
        out = []
        while count > 0:
            n = min(count, 120)
            out += self.c.read_holding(addr, n); addr += n; count -= n
        return out

    def close(self) -> None:
        self.c.close()
