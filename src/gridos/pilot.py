"""Deployment-configured, read-only telemetry collection for the customer dashboard."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from threading import Lock
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from gridos.l1_twin.bacnet_client import BacnetClient, BmsPoint, replay_bms
from gridos.l1_twin.modbus_mfm import METER_MAPS, MeterRegister, MfmReader, MfmReplay, MfmRtuReader
from gridos.l1_twin.opcua_bridge import OpcuaBridge, OpcuaPoint
from gridos.l1_twin.pal import Quality, Sample
from gridos.l5_intel.live_demand import LiveDemandMonitor
from gridos.l5_intel.tariff_optimizer import FlexibleLoad

_log = logging.getLogger(__name__)
MODULES = {
    "mfm_tcp": "mfm_opcua", "mfm_rtu": "mfm_opcua", "mfm_replay": "mfm_opcua", "opcua": "mfm_opcua",
    "bacnet": "bacnet_bms", "bacnet_replay": "bacnet_bms", "sunspec": "sunspec",
    "utility_snapshot": "utility_protocols",
}


class PilotSource:
    def __init__(self, config: dict):
        options = dict(config)
        self.kind = options.pop("kind")
        self.module = MODULES[self.kind]
        self.name = options.pop("name")
        self.interval = float(options.pop("interval_s", 1))
        if not isinstance(self.name, str) or not self.name or not 0.25 <= self.interval <= 60:
            raise ValueError("pilot sources need a name and an interval between 0.25 and 60 seconds")
        self.replay = self.kind.endswith("_replay")
        demand = options.pop("demand", None)
        self.monitor = None
        if demand is not None:
            if self.kind not in ("mfm_tcp", "mfm_rtu", "mfm_replay"):
                raise ValueError("maximum demand uses a main-feed meter with simultaneous kW and kVA")
            model = dict(demand)
            model["flexible_loads"] = tuple(FlexibleLoad(**v) for v in model.get("flexible_loads", ()))
            self.monitor = LiveDemandMonitor(**model)
        self.samples: dict[str, Sample] = {}
        self.demand: dict | None = None
        self.received_at: float | None = None
        self.connected = False
        self.error = ""
        self._io = Lock()
        self.reader = self._reader(options)

    def _reader(self, options: dict):
        if self.kind.startswith("mfm_"):
            from dataclasses import replace
            meter = METER_MAPS[options.pop("model")]
            if "word_order" in options:
                order = options.pop("word_order")
                if order not in ("big", "little"):
                    raise ValueError("word_order must be big or little")
                meter = replace(meter, word_order=order)
            if "registers" in options:
                registers = {r.point: r for r in meter.registers}
                for row in options.pop("registers"):
                    register = MeterRegister(**row)
                    if not 0 <= register.address <= 65532 or not isfinite(register.scale) or register.scale == 0:
                        raise ValueError("invalid meter register address or scale")
                    registers[register.point] = register
                meter = replace(meter, registers=tuple(registers.values()))
            if self.kind == "mfm_tcp":
                return MfmReader(meter, **options)
            if self.kind == "mfm_rtu":
                return MfmRtuReader(meter, **options)
            warmup = self.monitor is not None
            if warmup:
                options.setdefault("start", time.time() - 900)
            reader = MfmReplay(meter, sample_seconds=self.interval, **options)
            if warmup:
                for _ in range(round(900 / self.interval)):
                    self.update(reader.poll())
            return reader
        if self.kind == "opcua":
            points = [OpcuaPoint(**p) for p in options.pop("points")]
            password_env = options.pop("password_env", None)
            if "password" in options:
                raise ValueError("use password_env for OPC UA credentials")
            return OpcuaBridge(points=points, password=os.environ[password_env] if password_env else None, **options)
        if self.kind == "bacnet":
            points = [BmsPoint(**p) for p in options.pop("points")]
            return BacnetClient(points=points, **options)
        if self.kind == "bacnet_replay":
            return None
        return options

    def _poll(self) -> list[Sample]:
        with self._io:
            return self._poll_source()

    def _poll_source(self) -> list[Sample]:
        if self.kind == "bacnet_replay":
            return replay_bms()
        if self.kind == "utility_snapshot":
            data = json.loads(Path(self.reader["path"]).read_text(encoding="utf-8"))
            return [Sample(p["point"], p["value"], Quality(p.get("quality", "good")), float(p["ts"]), "utility_gateway")
                    for p in data["points"][:256]]
        if self.kind == "sunspec":
            from gridos.l1_twin.modbus_tcp import ModbusTcpBackend
            from gridos.l1_twin.sunspec import BASE, discover
            from gridos.l1_twin.sunspec_models import INV, MARKER, decode_inverter
            backend = ModbusTcpBackend(self.reader["host"], self.reader.get("port", 502),
                                       self.reader.get("unit", 1), operation_mode="SHADOW_READONLY")
            try:
                models = discover(backend, self.reader.get("base", BASE))
                ts = time.time()
                samples = [Sample(f"model.{model}.register_words", length, Quality.GOOD, ts, "sunspec")
                           for model, (_, length) in models.items()]
                inverter = next((mid for mid in INV if mid in models), None)
                if inverter is not None:
                    address, length = models[inverter]
                    if not 50 <= length <= 512:
                        raise ValueError("unexpected SunSpec inverter model length")
                    registers = backend.read_block(address + 2, length)
                    decoded = decode_inverter([*MARKER, inverter, length, *registers])
                    for key in ("ac_current_a", "ac_power_w", "frequency_hz", "apparent_va",
                                "reactive_var", "power_factor_pct", "energy_wh", "dc_power_w"):
                        value = decoded[key]
                        samples.append(Sample(key, value if value is not None else 0.0,
                                              Quality.GOOD if value is not None else Quality.INVALID, ts, "sunspec"))
                return samples
            finally:
                backend.close()
        return self.reader.poll()

    def update(self, samples: list[Sample]) -> None:
        now = time.time()
        valid = (Quality.GOOD, Quality.SUBSTITUTED) if self.replay else (Quality.GOOD,)
        clean = {s.point: s for s in samples if isinstance(s.value, (bool, int, float))
                 and isfinite(s.value) and isfinite(s.ts)}
        if self.kind == "opcua":
            self.samples.update(clean)
        else:
            self.samples = clean
        self.connected = any(s.quality in valid for s in clean.values())
        self.received_at = now
        self.error = "" if self.connected else "No valid telemetry in the latest acquisition"
        if self.monitor:
            active, apparent = clean.get("active_kw"), clean.get("apparent_kva")
            if active and apparent and active.quality in valid and apparent.quality in valid:
                kva, kw = float(apparent.value), max(0.0, float(active.value))
                if kva >= 0 and kw <= kva * 1.01:
                    self.demand = self.monitor.observe(apparent.ts, min(kw, kva), kva)
                    return
            self.monitor.clear()
            self.demand = None

    def snapshot(self) -> dict:
        now = time.time()
        stale = self.received_at is None or now - self.received_at > max(3, self.interval * 3)
        samples = []
        for s in self.samples.values():
            row = asdict(s)
            expired_snapshot = self.kind == "utility_snapshot" and now - s.ts > max(5, self.interval * 3)
            row["quality"] = Quality.STALE.value if stale or expired_snapshot else s.quality.value
            samples.append(row)
        has_fresh_data = any(s["quality"] in (Quality.GOOD.value, Quality.SUBSTITUTED.value) for s in samples)
        return {"name": self.name, "kind": self.kind, "replay": self.replay,
                "connected": self.connected and has_fresh_data, "received_at": self.received_at,
                "error": self.error, "demand": None if stale else self.demand, "samples": samples}

    def _close(self):
        with self._io:
            close = getattr(self.reader, "close", None)
            if close:
                close()

    async def run(self, is_licensed):
        try:
            while is_licensed(self.module):
                started = time.monotonic()
                try:
                    if self.kind == "opcua":
                        async with self.reader.subscribe(round(self.interval * 1000)) as batches:
                            async for batch in batches:
                                if not is_licensed(self.module):
                                    return
                                if batch:
                                    self.update(batch)
                                elif self.connected:
                                    self.received_at = time.time()
                    else:
                        self.update(await asyncio.to_thread(self._poll))
                except Exception as exc:
                    self.connected = False
                    self.error = f"Acquisition failed ({type(exc).__name__})"
                    self.demand = None
                    if self.monitor is not None:
                        self.monitor.clear()
                    _log.warning("Pilot source %s: %s", self.name, self.error)
                await asyncio.sleep(max(0.05, self.interval - (time.monotonic() - started)))
        finally:
            await asyncio.to_thread(self._close)


def load_sources(path: str, permitted_modules: set[str]) -> list[PilotSource]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    configs = data["sources"]
    if not configs or len(configs) > 16:
        raise ValueError("configure between one and sixteen pilot sources")
    names: set[str] = set()
    sources = []
    for config in configs:
        kind, name = config["kind"], config["name"]
        if MODULES.get(kind) not in permitted_modules:
            raise ValueError(f"pilot source type {kind!r} is outside the deployment edition")
        if name in names:
            raise ValueError(f"duplicate pilot source name {name!r}")
        names.add(name)
        sources.append(PilotSource(config))
    return sources
