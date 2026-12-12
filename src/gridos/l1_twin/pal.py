"""Protocol Adaptation Layer (V4 layer 1): write the point once, adapt everywhere.

One protocol-free *canonical model* (`PointSpec`: id, kind, unit, plausibility range, command limits) and per-protocol *bindings* (where that point lives in Modbus,
DNP3, IEC 61850 GOOSE, IEC 60870-5-104). Adapters turn decoded protocol structures into `Sample`s (engineering units, one quality vocabulary, one timestamp)
and canonical `Command`s into protocol-native requests. Everything above layer 1 sees only `Sample` and `Command`.

Command safety is done once, in `CommandGate` (not per protocol): writable flag, engineering limits, maximum step per command, minimum interval. A command that passes the gate is
then encoded by the adapter; one that fails never reaches a wire.
"""
from __future__ import annotations

import enum
import json
import struct
from dataclasses import dataclass, field
from typing import Any, Mapping

from gridos.l1_twin import dnp3, iec104, iec61850
from gridos.config import OperationMode
from gridos.l1_twin.interlock import CommandRejected, OperationInterlock, ShadowActionRecommendation, ShadowRecommendation, SimulatedImpact


class Quality(enum.Enum):
    GOOD = "good"
    INVALID = "invalid"            # source flagged invalid, value implausible, or undecodable
    STALE = "stale"                # not topical / blocked / too old
    SUBSTITUTED = "substituted"    # operator- or test-substituted


@dataclass(frozen=True)
class Sample:
    point: str
    value: float | bool
    quality: Quality
    ts: float
    source: str                    # "modbus:unit1" | "dnp3:10" | "iec61850:<gocb>" | "iec104:<ca>"


@dataclass(frozen=True)
class PointSpec:
    id: str
    kind: str                      # analog | binary
    unit: str = ""
    lo: float = float("-inf")      # plausibility range in engineering units
    hi: float = float("inf")
    writable: bool = False
    cmd_lo: float | None = None
    cmd_hi: float | None = None
    max_step: float | None = None  # largest allowed change relative to the last commanded value
    min_interval_s: float = 0.0
    bindings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


class PointMap:
    def __init__(self, points: list[PointSpec]) -> None:
        self.points = {p.id: p for p in points}
        if len(self.points) != len(points):
            raise ValueError("duplicate point id")

    @classmethod
    def from_json(cls, text: str) -> "PointMap":
        raw = json.loads(text)
        pts = []
        for d in raw["points"]:
            d = dict(d)
            for k in ("lo", "hi"):
                if k in d and isinstance(d[k], str):
                    d[k] = float(d[k])
            pts.append(PointSpec(**d))
        return cls(pts)

    def bound(self, proto: str) -> dict[str, PointSpec]:
        return {p.id: p for p in self.points.values() if proto in p.bindings}


def _checked(spec: PointSpec, value: float | bool, source: str, ts: float, q: Quality = Quality.GOOD) -> Sample:
    if spec.kind == "analog" and q is Quality.GOOD and not (spec.lo <= float(value) <= spec.hi):
        q = Quality.INVALID
    return Sample(spec.id, value, q, ts, source)


# ---------------------------------------------------------------------------------------------------------------------------- Modbus
_MB_WORDS = {"u16": 1, "s16": 1, "u32": 2, "s32": 2, "f32": 2}


class ModbusAdapter:
    proto = "modbus"

    def __init__(self, pmap: PointMap, unit: int = 1) -> None:
        self.spec = pmap.bound("modbus")
        self.unit = unit
        self.source = f"modbus:unit{unit}"

    def decode(self, regs: Mapping[int, int], ts: float) -> list[Sample]:
        out = []
        for pid, spec in self.spec.items():
            b = spec.bindings["modbus"]
            addr, typ = b["address"], b.get("type", "u16")
            n = _MB_WORDS[typ]
            if any(addr + i not in regs for i in range(n)):
                out.append(Sample(pid, 0.0, Quality.INVALID, ts, self.source))
                continue
            words = [regs[addr + i] & 0xFFFF for i in range(n)]
            if b.get("word_order") == "little":
                words.reverse()
            raw = b"".join(struct.pack(">H", word) for word in words)
            v = {"u16": lambda: struct.unpack(">H", raw)[0], "s16": lambda: struct.unpack(">h", raw)[0], "u32": lambda: struct.unpack(">I", raw)[0],
                 "s32": lambda: struct.unpack(">i", raw)[0], "f32": lambda: struct.unpack(">f", raw)[0]}[typ]()
            if spec.kind == "binary":
                out.append(Sample(pid, bool(int(v) & b.get("mask", 1)), Quality.GOOD, ts, self.source))
            else:
                out.append(_checked(spec, v * b.get("scale", 1.0) + b.get("offset", 0.0), self.source, ts))
        return out

    def encode_command(self, spec: PointSpec, value: float | bool) -> dict[int, int]:
        b = spec.bindings["modbus"]
        typ = b.get("type", "u16")
        raw = (int(bool(value)) if spec.kind == "binary" else (float(value) - b.get("offset", 0.0)) / b.get("scale", 1.0))
        pack = {"u16": lambda: struct.pack(">H", int(round(raw))), "s16": lambda: struct.pack(">h", int(round(raw))), "u32": lambda: struct.pack(">I", int(round(raw))),
                "s32": lambda: struct.pack(">i", int(round(raw))), "f32": lambda: struct.pack(">f", raw)}[typ]()
        return {b["address"] + i: struct.unpack(">H", pack[2 * i:2 * i + 2])[0] for i in range(len(pack) // 2)}


# ---------------------------------------------------------------------------------------------------------------------------- DNP3
class Dnp3Adapter:
    proto = "dnp3"

    def __init__(self, pmap: PointMap, outstation: int = 10) -> None:
        self.spec = pmap.bound("dnp3")
        self.source = f"dnp3:{outstation}"

    def decode(self, response: Mapping[str, Any], ts: float) -> list[Sample]:
        out = []
        for pid, spec in self.spec.items():
            b = spec.bindings["dnp3"]
            arr = response["analog" if b["kind"] == "analog" else "binary"]
            if b["index"] >= len(arr):
                out.append(Sample(pid, 0.0, Quality.INVALID, ts, self.source)); continue
            v = arr[b["index"]]
            out.append(Sample(pid, bool(v), Quality.GOOD, ts, self.source) if b["kind"] == "binary" else _checked(spec, v / b.get("scale", 1.0), self.source, ts))
        return out

    def encode_command(self, spec: PointSpec, value: float | bool) -> list[dnp3.Crob]:
        b = spec.bindings["dnp3"]
        if b["kind"] != "binary":
            raise ValueError("the DNP3 subset implemented here controls binary outputs (CROB) only; analogue set-points need Group 41, not implemented")
        return [dnp3.Crob(b["index"], 3 if value else 4)]


# ---------------------------------------------------------------------------------------------------------------------------- IEC 61850 GOOSE
class GooseAdapter:
    """GOOSE carries status/analogue datasets; the binding is the member index in the dataset."""
    proto = "iec61850"

    def __init__(self, pmap: PointMap, gocb_ref: str) -> None:
        self.spec = pmap.bound("iec61850")
        self.source = f"iec61850:{gocb_ref}"

    def decode(self, pdu: iec61850.GoosePdu, ts: float) -> list[Sample]:
        out = []
        for pid, spec in self.spec.items():
            b = spec.bindings["iec61850"]
            if b["index"] >= len(pdu.values):
                out.append(Sample(pid, 0.0, Quality.INVALID, ts, self.source)); continue
            v = pdu.values[b["index"]]
            q = Quality.SUBSTITUTED if pdu.simulation else Quality.GOOD
            if pdu.nds_com:
                q = Quality.INVALID                                  # needs commissioning: do not use
            out.append(Sample(pid, bool(v), q, ts, self.source) if spec.kind == "binary" else _checked(spec, float(v) / b.get("scale", 1.0), self.source, ts, q))
        return out

    def encode_dataset(self, values: Mapping[str, float | bool], size: int) -> list:
        ds: list = [0] * size
        for pid, v in values.items():
            b = self.spec[pid].bindings["iec61850"]
            ds[b["index"]] = bool(v) if self.spec[pid].kind == "binary" else int(round(float(v) * b.get("scale", 1.0)))
        return ds


# ---------------------------------------------------------------------------------------------------------------------------- IEC 104
class Iec104Adapter:
    proto = "iec104"

    def __init__(self, pmap: PointMap, common_addr: int = 1) -> None:
        self.spec = pmap.bound("iec104")
        self.by_ioa = {s.bindings["iec104"]["ioa"]: s for s in self.spec.values()}
        self.source = f"iec104:{common_addr}"

    def decode(self, a: iec104.Asdu, ts: float) -> list[Sample]:
        out = []
        for o in a.objects:
            spec = self.by_ioa.get(o.ioa)
            if spec is None:
                continue
            scale = spec.bindings["iec104"].get("scale", 1.0)
            q = Quality.GOOD
            if o.quality & iec104.IV:
                q = Quality.INVALID
            elif o.quality & (iec104.NT | iec104.BL):
                q = Quality.STALE
            elif o.quality & iec104.SB:
                q = Quality.SUBSTITUTED
            elif o.quality & iec104.OV:
                q = Quality.INVALID
            if spec.kind == "binary":
                out.append(Sample(spec.id, bool(o.value), q, o.time or ts, self.source))
            else:
                out.append(_checked(spec, float(o.value) / scale, self.source, o.time or ts, q))
        return out

    def encode_command(self, spec: PointSpec, value: float | bool, select: bool = False, common_addr: int = 1) -> iec104.Asdu:
        b = spec.bindings["iec104"]
        if spec.kind == "binary":
            return iec104.Asdu(iec104.C_SC_NA_1, iec104.COT_ACT, common_addr, [iec104.InfoObject(b["ioa"], bool(value), select=select)])
        return iec104.Asdu(iec104.C_SE_NC_1, iec104.COT_ACT, common_addr, [iec104.InfoObject(b["ioa"], float(value) * b.get("scale", 1.0), select=select)])


# ---------------------------------------------------------------------------------------------------------------------------- command gate
@dataclass(frozen=True)
class Command:
    point: str
    value: float | bool
    ts: float
    simulated_impact: SimulatedImpact | None = None


class CommandGate:
    """Check deployment mode before authorizing a canonical command."""

    def __init__(self, pmap: PointMap, operation_mode: OperationMode | None = None) -> None:
        self.pmap = pmap
        self.last: dict[str, tuple[float | bool, float]] = {}
        self._interlock = OperationInterlock.for_deployment(operation_mode)

    @classmethod
    def for_simulation(cls, pmap: PointMap) -> "CommandGate":
        """Allow the twin to model recommendations. Field transports still gate egress."""
        gate = cls(pmap)
        gate._interlock = OperationInterlock("CLOSED_LOOP")
        return gate

    @property
    def operation_mode(self) -> OperationMode:
        return self._interlock.operation_mode

    def authorise(self, point: str, value: float | bool, now: float, *,
                  impact: SimulatedImpact | None = None) -> Command:
        self._interlock.check("pal", "command", point, value, ts=now, impact=impact)
        spec = self.pmap.points.get(point)
        if spec is None:
            raise CommandRejected(f"unknown point {point}")
        if not spec.writable:
            raise CommandRejected(f"{point} is read-only")
        if spec.kind == "analog":
            v = float(value)
            if v != v or v in (float("inf"), float("-inf")):
                raise CommandRejected("non-finite command value")
            if spec.cmd_lo is not None and v < spec.cmd_lo or spec.cmd_hi is not None and v > spec.cmd_hi:
                raise CommandRejected(f"{point}: {v} outside command limits [{spec.cmd_lo}, {spec.cmd_hi}]")
            prev = self.last.get(point)
            if prev is not None:
                if spec.max_step is not None and abs(v - float(prev[0])) > spec.max_step:
                    raise CommandRejected(f"{point}: step {abs(v - float(prev[0])):.3g} exceeds max_step {spec.max_step}")
                if now - prev[1] < spec.min_interval_s:
                    raise CommandRejected(f"{point}: commands closer than {spec.min_interval_s}s")
            value = v
        else:
            value = bool(value)
            prev = self.last.get(point)
            if prev is not None and now - prev[1] < spec.min_interval_s:
                raise CommandRejected(f"{point}: commands closer than {spec.min_interval_s}s")
        self.last[point] = (value, now)
        return Command(point, value, now, impact)


def load_tagmap(path: str):
    """Declarative legacy-SCADA/EMS tag mapping (YAML/JSON) - see ``gridos.l1_twin.tagmap``."""
    from .tagmap import TagMap
    return TagMap.from_file(path)
