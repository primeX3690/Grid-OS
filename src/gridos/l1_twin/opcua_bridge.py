"""OPC UA read-only client for configured PLC nodes, loaded only for live polling."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timezone
from math import isfinite

from .pal import Quality, Sample


@dataclass(frozen=True)
class OpcuaPoint:
    point: str
    node_id: str
    scale: float = 1.0


class OpcuaBridge:
    def __init__(self, endpoint: str, points: list[OpcuaPoint], *, timeout: float = 3.0,
                 security: str | None = None, username: str | None = None,
                 password: str | None = None, client_factory=None):
        self.endpoint, self.points, self.timeout = endpoint, tuple(points), timeout
        self.security, self.username, self.password = security, username, password
        self._client_factory = client_factory

    @asynccontextmanager
    async def _session(self):
        factory = self._client_factory
        if factory is None:
            try:
                from asyncua import Client
            except ImportError as exc:
                raise RuntimeError("Install gridos[opcua] for live OPC UA polling") from exc
            factory = Client
        client = factory(self.endpoint, timeout=self.timeout)
        if self.security:
            await client.set_security_string(self.security)
        if self.username is not None:
            client.set_user(self.username)
        if self.password is not None:
            client.set_password(self.password)
        async with client:
            yield client

    async def poll(self) -> list[Sample]:
        out = []
        async with self._session() as client:
            for point in self.points:
                dv = await client.get_node(point.node_id).read_data_value(raise_on_bad_status=False)
                value = dv.Value.Value if dv.Value is not None else None
                ts = dv.SourceTimestamp or dv.ServerTimestamp
                epoch = time.time() if ts is None else (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).timestamp()
                quality = Quality.GOOD if dv.StatusCode is None or dv.StatusCode.is_good() else Quality.INVALID
                if isinstance(value, (float, int)) and not isinstance(value, bool):
                    value *= point.scale
                if not isinstance(value, (bool, int, float)) or not isfinite(value):
                    value, quality = 0.0, Quality.INVALID
                out.append(Sample(point.point, value, quality, epoch, "opcua"))
        return out
