"""Layer 1 — telemetry/driver abstraction (MQTT, Modbus, simulated).

Field drivers import their client library lazily so the core installs and
runs CPU-only without them. Install extras with `pip install gridos[field]`.
"""
from __future__ import annotations

import abc
import json
from dataclasses import dataclass
from typing import Callable

from .area import Area


@dataclass
class Measurement:
    point: str
    value: float
    ts: float
    quality: str = "good"


class TelemetryDriver(abc.ABC):
    @abc.abstractmethod
    def read(self) -> list[Measurement]: ...

    def write(self, point: str, value: float) -> None:
        raise NotImplementedError(f"{type(self).__name__} is read-only")


class SimulatedDriver(TelemetryDriver):
    """Reads measurements straight from an in-memory Area (twin <-> twin)."""

    def __init__(self, area: Area):
        self.area = area

    def read(self) -> list[Measurement]:
        s, t = self.area.snapshot(), self.area.t
        return [Measurement(f"{s['area']}/{k}", float(v), t)
                for k, v in s.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]

    def write(self, point: str, value: float) -> None:
        name, _, key = point.partition("/")
        if key.startswith("bat:"):
            b = next(b for b in self.area.batteries if b.name == key[4:])
            b.command(value)
        elif key.startswith("gen_set:"):
            g = next(g for g in self.area.generators if g.name == key[8:])
            g.p_set = value
        else:
            raise KeyError(point)


@dataclass(frozen=True)
class MqttTls:
    """TLS settings for the MQTT driver. `ca_certs` pins the CA that must have signed the broker; `certfile`/`keyfile` give a client certificate (mutual TLS) when the broker requires one.
    Certificate and host-name verification are always on (no `insecure` switch exists); TLS 1.2 is the floor."""
    ca_certs: str
    certfile: str | None = None
    keyfile: str | None = None


class MQTTDriver(TelemetryDriver):
    """MQTT subscriber (paho-mqtt). Topic payload: {"point": str, "value": float, "ts": float}.

    `tls=MqttTls(...)` switches to MQTT over TLS (conventionally port 8883); `require_tls=True` makes a missing `tls` an error, so a production configuration cannot silently fall back
    to plaintext. A failed handshake (unknown CA, wrong host name, missing client certificate) raises from the constructor instead of leaving a silently disconnected loop."""

    def __init__(self, host: str, topic: str = "gridos/telemetry/#", port: int = 1883, tls: "MqttTls | None" = None, require_tls: bool = False,
                 username: str | None = None, password: str | None = None):
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except ImportError as e:
            raise RuntimeError("MQTTDriver needs `pip install gridos[field]`") from e
        if require_tls and tls is None:
            raise ValueError("require_tls is set but no TLS configuration was given")
        self._buf: list[Measurement] = []
        self._c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        if tls is not None:
            import ssl
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)           # verifies certificate chain and host name
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_verify_locations(tls.ca_certs)
            if tls.certfile:
                ctx.load_cert_chain(tls.certfile, tls.keyfile)
            self._c.tls_set_context(ctx)
        if username is not None:
            self._c.username_pw_set(username, password)
        self._c.on_message = self._on_msg
        self._c.connect(host, port)
        self._c.subscribe(topic)
        self._c.loop_start()
        self._topic = topic

    def _on_msg(self, _c, _u, msg) -> None:
        d = json.loads(msg.payload)
        self._buf.append(Measurement(d["point"], float(d["value"]), float(d["ts"])))

    def read(self) -> list[Measurement]:
        out, self._buf = self._buf, []
        return out

    def write(self, point: str, value: float) -> None:
        self._c.publish(f"gridos/control/{point}", json.dumps({"value": value}))

    def close(self) -> None:
        self._c.loop_stop()
        self._c.disconnect()


class ModbusDriver(TelemetryDriver):
    """Modbus-TCP poller (pymodbus). `register_map`: point -> (address, scale)."""

    def __init__(self, host: str, register_map: dict[str, tuple[int, float]], port: int = 502, unit: int = 1):
        try:
            from pymodbus.client import ModbusTcpClient  # type: ignore
        except ImportError as e:
            raise RuntimeError("ModbusDriver needs `pip install gridos[field]`") from e
        self._c = ModbusTcpClient(host, port=port)
        self._map, self._unit = register_map, unit

    def read(self) -> list[Measurement]:
        import time
        out = []
        for point, (addr, scale) in self._map.items():
            rr = self._c.read_holding_registers(addr, count=1, slave=self._unit)
            if not rr.isError():
                out.append(Measurement(point, rr.registers[0] * scale, time.time()))
        return out


class TelemetryHub:
    """Fans in multiple drivers, normalizes into a latest-value store."""

    def __init__(self) -> None:
        self.drivers: list[TelemetryDriver] = []
        self.latest: dict[str, Measurement] = {}
        self.subscribers: list[Callable[[Measurement], None]] = []

    def add(self, d: TelemetryDriver) -> None:
        self.drivers.append(d)

    def poll(self) -> int:
        n = 0
        for d in self.drivers:
            for m in d.read():
                self.latest[m.point] = m
                for s in self.subscribers:
                    s(m)
                n += 1
        return n
