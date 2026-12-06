"""Asynchronous shared-state bus: the design note's "no waiting chain" between the five layers.

Every layer publishes into, and reads from, a shared twin state; nothing waits for another layer. The note's input/output matrix is DECLARED
here (``MATRIX``) and ENFORCED: a layer can publish only to the layers its row allows and can read only from the layers it lists.

    L1 in: sensors (+ L4's control commands)   out: L2 (logging), L4 (instant emergency)
    L2 in: L1                 out: L3 (verification tokens)
    L3 in: L1, L2             out: L4 (routing paths)
    L4 in: L1, L3, L5         out: L1 (control/trip), L5 (macro logging)
    L5 in: L4                 out: L4 (global targets / safety benchmarks)

Mailboxes are bounded and non-blocking (the newest message wins per topic), so a dead consumer never stalls a producer. ``Bus.run_layers``
runs each layer's step on its own thread at its own period; ``fault_bypass_latency`` measures L1 -> L4 -> breaker with L2/L3/L5 stalled.
Deviation from the matrix that already exists in this repository (documented in docs/FIELD_AND_GENERATION.md): L5 forecasts feed the L3 planner
directly in ``l3_packets.planner``; the strict bus has no such edge, so use ``strict=False`` to allow extra edges while still logging them.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

MATRIX = {
    "L1": {"in": {"L4"}, "out": {"L2", "L4"}},          # L1 takes no DATA from any layer (sensors only); its only inbound edge is L4's trip/control command
    "L2": {"in": {"L1"}, "out": {"L3"}},
    "L3": {"in": {"L1", "L2"}, "out": {"L4"}},
    "L4": {"in": {"L1", "L3", "L5"}, "out": {"L1", "L5"}},
    "L5": {"in": {"L4"}, "out": {"L4"}},
}


class BusError(Exception):
    pass


@dataclass
class Message:
    src: str
    dst: str
    topic: str
    payload: object
    t: float


class Bus:
    def __init__(self, strict: bool = True, depth: int = 64):
        self.strict, self.depth = strict, depth
        self.box: dict[tuple[str, str], deque] = {}
        self.lock = threading.Lock()
        self.rejected: list[tuple[str, str, str]] = []
        self.extra_edges: set[tuple[str, str]] = set()
        self.dropped = 0

    def publish(self, src: str, dst: str, topic: str, payload) -> bool:
        ok = dst in MATRIX[src]["out"] and src in MATRIX[dst]["in"]
        if not ok:
            if self.strict:
                self.rejected.append((src, dst, topic))
                raise BusError(f"{src} -> {dst} is not an edge of the declared matrix")
            self.extra_edges.add((src, dst))
        with self.lock:
            q = self.box.setdefault((src, dst), deque(maxlen=self.depth))
            if len(q) == q.maxlen:
                self.dropped += 1                              # oldest message drops: the producer never blocks
            q.append(Message(src, dst, topic, payload, time.perf_counter()))
        return True

    def read(self, dst: str, src: str, latest_only: bool = True) -> list[Message]:
        if self.strict and src not in MATRIX[dst]["in"]:
            self.rejected.append((src, dst, "read"))
            raise BusError(f"{dst} may not read from {src}")
        with self.lock:
            q = self.box.get((src, dst))
            if not q:
                return []
            out = [q[-1]] if latest_only else list(q)
            q.clear()
        return out

    def run_layers(self, steps: dict[str, Callable[["Bus"], None]], periods: dict[str, float], duration_s: float, stalled: set | None = None) -> dict:
        """Each layer's ``step(bus)`` runs on its own thread at its own period. ``stalled`` layers sleep inside their step (a hung process)."""
        stop = threading.Event(); counts = {k: 0 for k in steps}; errs: list = []

        def loop(name):
            nxt = time.perf_counter()
            while not stop.is_set():
                try:
                    if stalled and name in stalled:
                        stop.wait(0.05)
                    else:
                        steps[name](self)
                        counts[name] += 1
                except Exception as e:                           # a failing layer must not take the others down
                    errs.append((name, repr(e)))
                nxt += periods[name]
                stop.wait(max(nxt - time.perf_counter(), 0.0))
        th = [threading.Thread(target=loop, args=(n,), daemon=True) for n in steps]
        for t in th:
            t.start()
        time.sleep(duration_s); stop.set()
        for t in th:
            t.join(1.0)
        return {"steps": counts, "errors": errs}


def fault_bypass_latency(stalled: set | None = None, n: int = 200) -> dict:
    """L1 detects a fault and L4 trips the breaker through the direct L1 -> L4 -> L1 path while the layers in ``stalled`` do nothing."""
    bus = Bus(); lat = []; trips = []
    done = threading.Event()

    def l1(b: Bus):
        if len(trips) + len(lat) < n and not getattr(l1, "sent", False):
            l1.sent = True
            b.publish("L1", "L4", "fault", {"bus": 7, "kind": "short-circuit"})
        for m in b.read("L1", "L4"):
            lat.append(time.perf_counter() - m.payload["t0"]); done.set()

    def l4(b: Bus):
        for m in b.read("L4", "L1"):
            b.publish("L4", "L1", "trip", {"breaker": f"CB-{m.payload['bus']}", "t0": m.t})

    steps = {"L1": l1, "L4": l4, "L2": lambda b: None, "L3": lambda b: None, "L5": lambda b: None}
    per = {k: 0.001 for k in steps}
    r = bus.run_layers(steps, per, 0.3, stalled)
    return {"tripped": bool(lat), "latency_ms": (lat[0] * 1e3 if lat else None), "stalled": sorted(stalled or []), "layer_steps": r["steps"], "errors": r["errors"][:3]}
