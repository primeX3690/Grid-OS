"""BACnet/IP ReadProperty for direct, unsegmented UDP devices on a configured BMS."""
from __future__ import annotations

import socket
import struct
import time
from dataclasses import dataclass
from math import isfinite

from .pal import Quality, Sample


@dataclass(frozen=True)
class BmsPoint:
    point: str
    object_type: int
    instance: int
    property_id: int = 85  # present-value
    scale: float = 1.0

    def __post_init__(self):
        if not (0 <= self.object_type < 1024 and 0 <= self.instance < 4194303 and 0 <= self.property_id <= 0xFFFFFFFF):
            raise ValueError("invalid BACnet object or property ID")


# Illustrative object instances. Each BMS installation supplies its own point list.
BMS_DEMO_POINTS = (
    BmsPoint("ups.load_kw", 0, 1),
    BmsPoint("bess.soc_pct", 0, 2),
    BmsPoint("pdu.load_kw", 0, 3),
    BmsPoint("crac.supply_c", 0, 4),
    BmsPoint("dg.on_generator_supply", 3, 5),
    BmsPoint("chiller.load_kw", 0, 6),
    BmsPoint("crac.load_kw", 0, 7),
)


def _object_property(p: BmsPoint) -> bytes:
    size = max(1, (p.property_id.bit_length() + 7) // 8)
    return b"\x0c" + struct.pack(">I", p.object_type << 22 | p.instance) + bytes([0x18 | size]) + p.property_id.to_bytes(size, "big")


def _read_request(p: BmsPoint, invoke_id: int) -> bytes:
    payload = b"\x01\x04\x00\x03" + bytes((invoke_id, 12)) + _object_property(p)
    return struct.pack(">BBH", 0x81, 0x0A, 4 + len(payload)) + payload


def _read_value(packet: bytes, p: BmsPoint, invoke_id: int) -> float | bool:
    identity = _object_property(p)
    if len(packet) < 10 or packet[:2] != b"\x81\x0a" or int.from_bytes(packet[2:4], "big") != len(packet):
        raise ValueError("invalid BACnet/IP envelope")
    if packet[4] != 1 or packet[5] & 0xFC or packet[6:9] != bytes((0x30, invoke_id, 12)):
        raise ValueError("unsupported or unmatched ReadProperty acknowledgement")
    field = packet[9:]
    if not field.startswith(identity + b"\x3e") or field[-1:] != b"\x3f":
        raise ValueError("mismatched BACnet object or property")
    value = field[len(identity) + 1:-1]
    if not value or value[0] & 8:
        raise ValueError("expected scalar BACnet value")
    tag, length = value[0] >> 4, value[0] & 7
    data = value[1:]
    if tag == 1 and length in (0, 1) and not data:
        return bool(length)
    if length == 5 and data:
        length, data = data[0], data[1:]
    if len(data) != length:
        raise ValueError("invalid BACnet value length")
    if tag in (2, 3, 9) and 1 <= length <= 4:
        result = int.from_bytes(data, "big", signed=tag == 3)
        if tag == 9 and p.object_type in (3, 4, 5) and p.property_id == 85 and result in (0, 1):
            return bool(result)
        return float(result * p.scale)
    if (tag, length) in ((4, 4), (5, 8)):
        return struct.unpack(">f" if tag == 4 else ">d", data)[0] * p.scale
    raise ValueError("unsupported BACnet application type")


class BacnetClient:
    def __init__(self, host: str, points: list[BmsPoint] | tuple[BmsPoint, ...], *,
                 port: int = 47808, timeout: float = 0.5):
        self.address, self.points, self.timeout = (host, port), tuple(points), timeout

    def poll(self) -> list[Sample]:
        samples = []
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(self.address)
            sock.settimeout(self.timeout)
            for i, point in enumerate(self.points):
                invoke = i % 256
                quality = Quality.GOOD
                try:
                    sock.send(_read_request(point, invoke))
                    value = _read_value(sock.recv(2048), point, invoke)
                    if not isfinite(value):
                        raise ValueError("non-finite BACnet measurement")
                except (OSError, ValueError):
                    value, quality = 0.0, Quality.INVALID
                samples.append(Sample(point.point, value, quality, time.time(), "bacnet_ip"))
        return samples


def replay_bms() -> list[Sample]:
    values = (540.0, 77.5, 511.0, 19.8, False, 116.0, 54.0)
    now = time.time()
    return [Sample(p.point, v, Quality.SUBSTITUTED, now, "bacnet_replay") for p, v in zip(BMS_DEMO_POINTS, values)]
