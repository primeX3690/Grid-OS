"""OPC UA read-only client for configured PLC nodes, loaded only for live polling."""
from __future__ import annotations

import time
import asyncio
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
                out.append(_sample(point, dv))
        return out

    @asynccontextmanager
    async def subscribe(self, period_ms: int = 1000):
        """Yield an async stream of the latest tag changes for each configured node."""
        if period_ms < 100 or not self.points:
            raise ValueError("OPC UA subscriptions require configured tags and a period of at least 100 ms")
        pending: dict[str, Sample] = {}
        changed = asyncio.Event()

        async with self._session() as client:
            nodes = [client.get_node(point.node_id) for point in self.points]
            points_by_node = {node.nodeid: point for node, point in zip(nodes, self.points)}

            class Handler:
                def datachange_notification(self, node, value, data):
                    point = points_by_node.get(node.nodeid)
                    if point is not None:
                        pending[point.point] = _sample(point, data.monitored_item.Value)
                        changed.set()

            async def updates():
                while True:
                    try:
                        await asyncio.wait_for(changed.wait(), timeout=max(1.0, period_ms / 1000))
                    except asyncio.TimeoutError:
                        await client.check_connection()
                        yield []
                        continue
                    batch = list(pending.values())
                    pending.clear()
                    changed.clear()
                    yield batch

            subscription = await client.create_subscription(period_ms, Handler())
            try:
                handles = await subscription.subscribe_data_change(nodes, queuesize=1, sampling_interval=period_ms)
                if not all(isinstance(handle, int) for handle in handles):
                    raise OSError("one or more OPC UA tags could not be subscribed")
                yield updates()
            finally:
                await subscription.delete()


def _sample(point: OpcuaPoint, dv) -> Sample:
    value = dv.Value.Value if dv.Value is not None else None
    ts = dv.SourceTimestamp or dv.ServerTimestamp
    epoch = time.time() if ts is None else (ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)).timestamp()
    quality = Quality.GOOD if dv.StatusCode is None or dv.StatusCode.is_good() else Quality.INVALID
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        value *= point.scale
    if not isinstance(value, (bool, int, float)) or not isfinite(value):
        value, quality = 0.0, Quality.INVALID
    return Sample(point.point, value, quality, epoch, "opcua")
