"""Federates and the lock-step master for the 0.5 s exchange.

PowerFederate  : the RMS/phasor-level power system (CoupledSimulation) — never EMT.
ControlFederate: the communication-side controller (stand-in for the control centre / external ns-3 or OMNeT++ model).
CoSimMaster    : advances power one exchange step, ships telemetry up, receives commands down, schedules actuation at the
                 command's arrival time, and falls back to edge autonomy when a command misses its deadline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from .link import ReliableChannel, UdpEndpoint


class PowerFederate:
    def __init__(self, sim, agents=None, dt: float = 0.02):
        self.sim, self.agents, self.dt = sim, agents, dt

    def advance(self, step_s: float) -> None:
        self.sim.advance(step_s, self.dt, self.agents)

    @property
    def t(self) -> float:
        return self.sim.t

    def telemetry(self) -> dict:
        g, st = self.sim.grid, self.sim.last_state
        loading = st._loading if (st is not None and st.converged) else None
        return {"t": round(self.sim.t, 3),
                "f": {n: round(a.f, 4) for n, a in self.sim.msys.areas.items()},
                "demand": {n: round(a.demand_mw, 2) for n, a in self.sim.msys.areas.items()},
                "loading": None if loading is None else [None if x != x else round(float(x), 1) for x in loading],
                "min_vm": None if st is None or not st.converged else round(st.min_vm, 4)}

    def schedule_command(self, t_apply: float, cmd: dict, apply: Callable) -> None:
        self.sim.schedule(t_apply, lambda s: apply(s, cmd))


@dataclass
class ControlFederate:
    decide: Callable[[dict], dict | None]
    compute_s: float = 0.01
    seen: list = field(default_factory=list)

    def on_telemetry(self, step: int, tel: dict):
        self.seen.append(step)
        return self.decide(tel), self.compute_s


@dataclass
class CoSimStats:
    steps: int = 0
    up_delivered: int = 0
    up_lost: int = 0
    commands_applied: int = 0
    deadline_misses: int = 0
    latencies_s: list = field(default_factory=list)


class CoSimMaster:
    def __init__(self, up: ReliableChannel, down: ReliableChannel, step_s: float = 0.5, deadline_s: float = 0.45):
        self.up, self.down, self.step_s, self.deadline_s = up, down, step_s, deadline_s
        self.stats = CoSimStats()
        self.log: list = []

    def run(self, power: PowerFederate, control: ControlFederate, duration_s: float, apply: Callable) -> CoSimStats:
        n = int(round(duration_s / self.step_s))
        for k in range(n):
            power.advance(self.step_s)
            t = power.t
            self.stats.steps += 1
            tel = power.telemetry()
            r_up = self.up.send(k, json.dumps(tel).encode(), t)
            if not r_up.delivered:
                self.stats.up_lost += 1
                self.log.append((k, "UPLINK_LOST"))
                continue
            self.stats.up_delivered += 1
            cmd, comp = control.on_telemetry(k, json.loads(self.up.rx.delivered[-1][1]) if self.up.rx.delivered and self.up.rx.delivered[-1][0] == k else tel)
            if not cmd:
                continue
            r_dn = self.down.send(k, json.dumps(cmd).encode(), r_up.t_delivered + comp)
            if r_dn.delivered and r_dn.t_delivered <= t + self.deadline_s:
                self.stats.latencies_s.append(r_dn.t_delivered - t)
                self.stats.commands_applied += 1
                power.schedule_command(r_dn.t_delivered, cmd, apply)
                self.log.append((k, "APPLIED", round(r_dn.t_delivered - t, 3)))
            else:
                self.stats.deadline_misses += 1
                self.log.append((k, "DEADLINE_MISS"))
        return self.stats

    def health(self) -> dict:
        return {"up": self.up.stats, "down": self.down.stats, **vars(self.stats)}


class ExternalControlFederate:
    """Control federate living in ANOTHER PROCESS (an ns-3 app, an OMNeT++ model, or any program that speaks the GOCS frames
    over UDP). Telemetry goes out reliably on channel 0; the federate must answer every step on channel 1 (a command dict, or
    {"noop": true}). Wall-clock time spent waiting is charged to the exchange as latency."""

    def __init__(self, ep: UdpEndpoint, timeout_s: float = 0.4):
        self.ep, self.timeout_s = ep, timeout_s
        self.replies: dict = {}

    def on_telemetry(self, step: int, tel: dict):
        import time
        self.ep.send(step, json.dumps(tel).encode())
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.timeout_s:
            self.ep.pump()
            while self.ep.inbox:
                s, payload, _ = self.ep.inbox.pop(0)
                self.replies[s] = json.loads(payload)
            if step in self.replies:
                cmd = self.replies.pop(step)
                return (None if cmd.get("noop") else cmd), time.monotonic() - t0
        return None, self.timeout_s


def run_external(master: "CoSimMaster", power: PowerFederate, ext: ExternalControlFederate, duration_s: float, apply: Callable) -> CoSimStats:
    """Lock-step loop against an external simulator process (replaces the in-process up/down channels)."""
    n = int(round(duration_s / master.step_s))
    for k in range(n):
        power.advance(master.step_s)
        t = power.t
        master.stats.steps += 1
        tel = power.telemetry()
        cmd, lat = ext.on_telemetry(k, tel)
        if lat >= ext.timeout_s and cmd is None and k not in ext.replies:
            master.stats.up_lost += 1; master.log.append((k, "NO_REPLY")); continue
        master.stats.up_delivered += 1
        if cmd:
            if lat <= master.deadline_s:
                master.stats.commands_applied += 1; master.stats.latencies_s.append(lat)
                power.schedule_command(t + lat, cmd, apply); master.log.append((k, "APPLIED", round(lat, 3)))
            else:
                master.stats.deadline_misses += 1; master.log.append((k, "DEADLINE_MISS"))
    return master.stats
