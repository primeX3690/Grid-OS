"""Layer 1 — real wire transport for Hardware-in-the-Loop (binary UDP, fixed-step).

Frame (big-endian):  magic 'GOSH' | version u8 | seq u32 | n u16 | n * float64
Request  = setpoints in agreed channel order (NaN = leave unchanged)
Response = [t, measurements...] in agreed channel order, same seq.
Opal-RT / RTDS gateways implement the same fixed-step exchange (UDP, or Modbus/GOOSE
bridged to it); `HILPlantServer` is the software stand-in used for validation.
"""
from __future__ import annotations

import math
import socket
import struct
import threading
from gridos.config import OperationMode
from .interlock import OperationInterlock

from .area import Area
from .hil import HILBridge, HILFrame, LoopbackHIL

HDR = struct.Struct("!4sBIH")
MAGIC, VERSION = b"GOSH", 1


class HILTimeout(Exception):
    pass


def pack(seq: int, values: list[float]) -> bytes:
    return HDR.pack(MAGIC, VERSION, seq, len(values)) + struct.pack(f"!{len(values)}d", *values)


def unpack(data: bytes):
    magic, ver, seq, n = HDR.unpack_from(data)
    if magic != MAGIC or ver != VERSION:
        raise ValueError("bad frame")
    if len(data) != HDR.size + 8 * n:
        raise ValueError("truncated frame")
    return seq, list(struct.unpack_from(f"!{n}d", data, HDR.size))


class UdpHILTransport(HILBridge):
    def __init__(self, host: str, port: int, setpoint_channels: list[str], measurement_channels: list[str],
                 timeout_s: float = 0.25, retries: int = 2, step_s: float = 0.05, *,
                 operation_mode: OperationMode | None = None):
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self.addr, self.sp_ch, self.m_ch = (host, port), setpoint_channels, measurement_channels
        self.timeout, self.retries, self.step_s = timeout_s, retries, step_s
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout_s)
        self.seq = 0
        self.watchdog_trips = 0
        self.last_frame: HILFrame | None = None

    def exchange(self, setpoints: dict[str, float]) -> HILFrame:
        if setpoints:
            self._interlock.check("hil_exchange", "setpoints", str(self.addr), setpoints)
        self.seq += 1
        req = pack(self.seq, [setpoints.get(c, math.nan) for c in self.sp_ch])
        for _ in range(self.retries + 1):
            self.sock.sendto(req, self.addr)
            try:
                while True:
                    seq, vals = unpack(self.sock.recv(65535))
                    if seq == self.seq:
                        break
                frame = HILFrame(vals[0], dict(zip(self.m_ch, vals[1:])))
                self.last_frame = frame
                return frame
            except socket.timeout:
                continue
        self.watchdog_trips += 1       # caller keeps last setpoints / falls back to autonomous control
        raise HILTimeout(f"no HIL reply after {self.retries + 1} tries")

    def close(self) -> None:
        self.sock.close()


class HILPlantServer(threading.Thread):
    """UDP 'plant' answering fixed-step exchanges from a software twin (stands in for Opal-RT/RTDS)."""

    def __init__(self, area: Area, setpoint_channels: list[str], measurement_channels: list[str],
                 host: str = "127.0.0.1", port: int = 0, step_s: float = 0.05):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port)); self.sock.settimeout(0.1)
        self.port = self.sock.getsockname()[1]
        self.hil = LoopbackHIL(area, step_s)
        self.sp_ch, self.m_ch = setpoint_channels, measurement_channels
        self._halt = threading.Event()
        self.drop_next = 0               # test hook: simulate lost replies

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                data, addr = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                seq, vals = unpack(data)
            except ValueError:
                continue
            if self.drop_next > 0:
                self.drop_next -= 1
                continue
            sp = {c: v for c, v in zip(self.sp_ch, vals) if not math.isnan(v)}
            frame = self.hil.exchange(sp)
            self.sock.sendto(pack(seq, [frame.t] + [frame.measurements[c] for c in self.m_ch]), addr)

    def stop(self) -> None:
        self._halt.set(); self.join(timeout=1); self.sock.close()
