"""Layer 4 — kinetic control loop (autonomous anomaly resolution, no human in the loop).

Turns protection decisions (``cascade_protection.Action``) into field commands:

    SHED     -> isolate feeders (never one tagged protected), lowest priority first, until the planned MW are covered
    REROUTE  -> open the bypassed corridor's breaker + announce the route change
    ISLAND   -> open every breaker on the island's cut set
    CURTAIL  -> limit inverter output (over-frequency)

Interlocks: protected feeders are never opened by SHED; a breaker is not operated more than ``max_ops_per_min`` times
(anti-chatter); every command is time-stamped from the trigger so the loop reports its own decision latency.

Latency, stated plainly: this is software.  ``loop_us`` is the measured time from receiving an action to having every
command encoded and handed to the sink (tens to hundreds of microseconds in CPython for the sizes tested).  Microsecond-
level *tripping* is done by protection relays / IEDs; this loop's commands reach them as IEC 61850 GOOSE (``GooseTripSink``)
whose own transfer budget is a few milliseconds, so end-to-end figures belong to the field test, not to this module.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from gridos.config import OperationMode
from gridos.l1_twin.interlock import OperationBlocked, OperationInterlock

from .cascade_protection import Action


@dataclass
class Command:
    kind: str                    # OPEN_BREAKER | ISOLATE_FEEDER | ROUTE_CHANGE | INVERTER_LIMIT | STORAGE_DISCHARGE
    target: str
    value: float = 0.0
    reason: str = ""
    issued_us: float = 0.0       # microseconds after the action was received


@dataclass
class Feeder:
    name: str
    sector: str
    mw: float
    protected: bool = False
    closed: bool = True


class CommandSink:
    def send(self, cmd: Command) -> None:
        raise NotImplementedError


class RecordingSink(CommandSink):
    def __init__(self) -> None:
        self.sent: list[Command] = []

    def send(self, cmd: Command) -> None:
        self.sent.append(cmd)


class GooseTripSink(CommandSink):
    """Encodes breaker/isolation commands as GOOSE data-set changes (frames collected in ``frames``)."""

    def __init__(self, publisher=None, *, operation_mode: OperationMode | None = None):
        from gridos.l1_twin.iec61850 import GoosePublisher
        self.pub = publisher or GoosePublisher("GRIDOS/LLN0$GO$kinetic", "GRIDOS/LLN0$kinetic", "kinetic")
        self.frames: list[bytes] = []
        self._n = 0
        self._interlock = OperationInterlock.for_deployment(operation_mode)

    def send(self, cmd: Command) -> None:
        self._interlock.check("iec61850_goose", cmd.kind, cmd.target, cmd.value)
        self._encode(cmd)

    def _encode(self, cmd: Command) -> None:
        self._n += 1
        trip = cmd.kind in ("OPEN_BREAKER", "ISOLATE_FEEDER")
        self.frames += self.pub.publish([trip, int(self._n)], time.time())


class KineticLoop:
    def __init__(self, sink: CommandSink, feeders: list[Feeder] | None = None, max_ops_per_min: int = 6):
        self.sink, self.feeders = sink, {f.name: f for f in (feeders or [])}
        self.max_ops = max_ops_per_min
        self._ops: dict[str, list] = {}
        self.log: list[Command] = []
        self.latencies_us: list[float] = []
        self.refused: list[tuple] = []

    def _send(self, t0: float, kind: str, target: str, value: float = 0.0, reason: str = "") -> Command | None:
        if kind == "OPEN_BREAKER":
            hist = [x for x in self._ops.get(target, []) if t0 - x < 60.0]
            if len(hist) >= self.max_ops:
                self.refused.append((target, "anti-chatter"))
                return None
            hist.append(t0)
            self._ops[target] = hist
        c = Command(kind, target, value, reason, (time.perf_counter() - t0) * 1e6)
        try:
            self.sink.send(c)
        except OperationBlocked as exc:
            self.refused.append((target, str(exc)))
            return None
        self.log.append(c)
        return c

    def _isolate(self, t0: float, by_class: dict, reason: str) -> list[Command]:
        out = []
        for sector, mw in sorted(by_class.items(), key=lambda kv: -kv[1]):
            need = mw
            cand = sorted((f for f in self.feeders.values() if f.sector == sector and f.closed),
                          key=lambda f: -f.mw)
            for f in cand:
                if need <= 1e-9:
                    break
                if f.protected:
                    self.refused.append((f.name, "protected feeder"))
                    continue
                f.closed = False
                need -= f.mw
                c = self._send(t0, "ISOLATE_FEEDER", f.name, f.mw, reason)
                if c:
                    out.append(c)
        return out

    def handle(self, action: Action) -> list[Command]:
        t0 = time.perf_counter()
        cmds: list[Command] = []
        why = f"{action.trigger.kind}@{action.trigger.where}"
        if action.kind == "SHED" and action.detail is not None:
            cmds += self._isolate(t0, {k: v for k, v in action.detail.by_class.items() if v > 1e-9}, why)
        elif action.kind == "REROUTE":
            for a, b in action.detail.blocked:
                for c in (self._send(t0, "OPEN_BREAKER", f"{a}-{b}", 0.0, why),
                          self._send(t0, "ROUTE_CHANGE", f"{a}-{b}", len(action.detail.moved_packets), why)):
                    if c:
                        cmds.append(c)
        elif action.kind == "ISLAND":
            for a, b, _f, _c in action.detail.cut_edges:
                c = self._send(t0, "OPEN_BREAKER", f"{a}-{b}", 0.0, why)
                if c:
                    cmds.append(c)
        elif action.kind == "CURTAIL":
            c = self._send(t0, "INVERTER_LIMIT", "all-variable", action.mw, why)
            if c:
                cmds.append(c)
        self.latencies_us.append((time.perf_counter() - t0) * 1e6)
        return cmds

    @property
    def loop_us(self) -> float:
        return max(self.latencies_us) if self.latencies_us else 0.0


def measure_goose_loopback(n: int = 500, host: str = "127.0.0.1") -> dict:
    """End-to-end command latency over a real UDP loopback socket: action -> kinetic decision -> GOOSE PDU encode -> send -> receive -> decode.

    Measured numbers are what this host's Python + loopback gives (microseconds); a real substation adds the network and the IED's own
    processing, and real GOOSE is a layer-2 Ethernet multicast (the PDU is identical, the carrier here is UDP).  Use it to size the software
    share of the budget, not to claim a field latency."""
    import socket
    from gridos.l1_twin.iec61850 import GoosePublisher, decode_frame
    from gridos.l4_ai.anomaly_trigger import Trigger
    from gridos.l4_ai.islanding import IslandPlan
    if host != "127.0.0.1":
        raise ValueError("GOOSE timing benchmark requires the IPv4 loopback address")
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind((host, 0)); rx.settimeout(1.0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = rx.getsockname()
    plan = IslandPlan(frozenset({"B"}), [("A", "B", 120, 100)], 300, 480, 180, 0, {}, 0, 150, 150, 0.7, True, 1.0)
    act = Action(0.0, Trigger(0.0, "PHASE", "ACT", "A-B", 40.0, "REROUTE"), "ISLAND", plan, 180.0)
    class LoopbackSink(GooseTripSink):
        def send(self, cmd: Command) -> None:
            self._encode(cmd)

    publisher = GoosePublisher("GRIDOS/LLN0$GO$kinetic", "GRIDOS/LLN0$kinetic", "kinetic", simulation=True)
    sink = LoopbackSink(publisher)
    loop = KineticLoop(sink, max_ops_per_min=10 ** 9)
    e2e, dec, lost = [], [], 0
    for _ in range(n):
        t0 = time.perf_counter()
        before = len(sink.frames)
        loop.handle(act)
        t_dec = time.perf_counter()
        tx.sendto(sink.frames[before], addr)
        try:
            data, _ = rx.recvfrom(2048)
        except OSError:
            lost += 1
            continue
        ok = decode_frame(data) is not None
        t1 = time.perf_counter()
        if ok:
            e2e.append((t1 - t0) * 1e6); dec.append((t_dec - t0) * 1e6)
    rx.close(); tx.close()
    import numpy as np
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else float("nan")
    return {"n": n, "lost": lost, "decision_us_p50": q(dec, 50), "decision_us_p99": q(dec, 99),
            "end_to_end_us_p50": q(e2e, 50), "end_to_end_us_p99": q(e2e, 99), "end_to_end_us_max": max(e2e) if e2e else float("nan")}
