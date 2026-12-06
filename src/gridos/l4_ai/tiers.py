"""Latency-tiered coordination (V4 layer 4): three loops that never wait for each other.

    FAST         1–10 ms   local IED/edge reflex ONLY: fault and frequency trips. No optimisation, no I/O, no network, no ledger.
    OPERATIONAL  100 ms–2 s  state estimation, AC-OPF, BESS synchronisation.
    PLANNING     minutes–hours  forecasting, storage allocation, unit commitment/dispatch plans.

Rules enforced (not just documented):
  * registration: a FAST handler must be a plain function of one measurement, declare kind FAULT or FREQ, and its source may not reference optimisation, I/O, sleep,
    threading or network names (AST scan). OPERATIONAL/PLANNING handlers must declare a known purpose.
  * runtime: every call is timed against the tier deadline; an overrun is counted and its output DISCARDED (a late setpoint is worse than none).
  * isolation: tiers run in their own threads on a latest-value `Snapshot` (reads never block on a writer for longer than a pointer swap); a stalled or dead slow tier
    cannot delay the FAST loop. FAST emits only `Reflex` actions; OPERATIONAL emits `Setpoint`s with a TTL; PLANNING emits `Plan`s that OPERATIONAL treats as targets.
The Rust crate `native/gridos-edge` is the production implementation of the FAST tier; this module is the specification, the reference runtime and the conformance rule set.
"""
from __future__ import annotations

import ast
import enum
import inspect
import statistics
import textwrap
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class Tier(enum.Enum):
    FAST = "fast"
    OPERATIONAL = "operational"
    PLANNING = "planning"


@dataclass(frozen=True)
class TierSpec:
    period_s: tuple[float, float]       # allowed scheduling period range
    deadline_s: float                   # a call taking longer than this is an overrun
    purposes: frozenset[str]


SPECS = {
    Tier.FAST: TierSpec((0.001, 0.010), 0.010, frozenset({"FAULT", "FREQ"})),
    Tier.OPERATIONAL: TierSpec((0.1, 2.0), 2.0, frozenset({"STATE_ESTIMATION", "ACOPF", "BESS_SYNC"})),
    Tier.PLANNING: TierSpec((60.0, 86400.0), 3600.0, frozenset({"FORECAST", "STORAGE_ALLOCATION", "DISPATCH_PLAN"})),
}

FORBIDDEN_IN_FAST = frozenset({"numpy", "scipy", "np", "sp", "open", "print", "sleep", "socket", "requests", "urllib", "threading", "subprocess", "input", "eval", "exec",
                               "acopf", "solve_acopf", "estimate", "ledger", "DagLedger", "minimize", "linprog"})


class TierViolation(Exception):
    pass


@dataclass(frozen=True)
class Reflex:
    action: str                 # TRIP | SHED | BLOCK
    target: str
    reason: str


@dataclass(frozen=True)
class Setpoint:
    target: str
    value: float
    unit: str
    ttl_s: float
    issued: float = 0.0


@dataclass(frozen=True)
class Plan:
    horizon_s: float
    targets: dict[str, float] = field(default_factory=dict)


class Snapshot:
    """Latest-value store: writers replace an immutable mapping, readers take the current reference. No reader waits for computation."""

    def __init__(self) -> None:
        self._d: dict[str, Any] = {}
        self._lock = threading.Lock()

    def put(self, **kv: Any) -> None:
        with self._lock:
            self._d = {**self._d, **kv}

    def get(self) -> dict[str, Any]:
        return self._d


def _scan_names(fn: Callable) -> set[str]:
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, SyntaxError):
        raise TierViolation(f"cannot inspect source of {getattr(fn, '__name__', fn)}: a FAST handler must be defined in a source file")
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.name.split(".")[0] for a in node.names)
            if isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
    return names


@dataclass
class Stats:
    calls: int = 0
    overruns: int = 0
    discarded: int = 0
    errors: int = 0
    durations_s: list[float] = field(default_factory=list)

    def p99_s(self) -> float:
        d = sorted(self.durations_s)
        return d[min(len(d) - 1, int(0.99 * len(d)))] if d else 0.0


@dataclass
class Handler:
    name: str
    tier: Tier
    purpose: str
    fn: Callable[..., Any]
    period_s: float
    stats: Stats = field(default_factory=Stats)


class TieredController:
    def __init__(self) -> None:
        self.snapshot = Snapshot()
        self.handlers: list[Handler] = []
        self.actions: list[Any] = []                 # everything emitted, in order, with the tier that produced it
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # --- registration (static rules) -----------------------------------------------------------------------------------------------
    def register(self, tier: Tier, purpose: str, fn: Callable[..., Any], period_s: float, name: str | None = None) -> Handler:
        spec = SPECS[tier]
        if purpose not in spec.purposes:
            raise TierViolation(f"{purpose} is not a {tier.value}-tier function (allowed: {sorted(spec.purposes)})")
        lo, hi = spec.period_s
        if not lo <= period_s <= hi:
            raise TierViolation(f"{tier.value} period {period_s}s outside {lo}–{hi}s")
        if tier is Tier.FAST:
            if inspect.iscoroutinefunction(fn) or len(inspect.signature(fn).parameters) != 1:
                raise TierViolation("FAST handler must be a plain function of exactly one local measurement")
            bad = _scan_names(fn) & FORBIDDEN_IN_FAST
            if bad:
                raise TierViolation(f"FAST handler references forbidden names {sorted(bad)}: the reflex loop may not optimise, block, or talk to the network/ledger")
        h = Handler(name or getattr(fn, "__name__", purpose), tier, purpose, fn, period_s)
        self.handlers.append(h)
        return h

    # --- one call, timed and checked -----------------------------------------------------------------------------------------------
    def _invoke(self, h: Handler, *args: Any) -> Any:
        spec = SPECS[h.tier]
        t0 = time.perf_counter()
        try:
            out = h.fn(*args)
        except Exception:
            h.stats.errors += 1
            return None
        dt = time.perf_counter() - t0
        h.stats.calls += 1
        h.stats.durations_s.append(dt)
        if dt > spec.deadline_s:
            h.stats.overruns += 1
            h.stats.discarded += 1
            return None                                              # a late answer is dropped, never applied
        if out is None:
            return None
        outs = out if isinstance(out, list) else [out]
        want = {Tier.FAST: Reflex, Tier.OPERATIONAL: Setpoint, Tier.PLANNING: Plan}[h.tier]
        for o in outs:
            if not isinstance(o, want):
                raise TierViolation(f"{h.tier.value}-tier handler {h.name} returned {type(o).__name__}; only {want.__name__} is allowed from this tier")
        with self._lock:
            self.actions.extend((h.tier, o, time.perf_counter()) for o in outs)
        return out

    # --- runtime: one thread per tier ----------------------------------------------------------------------------------------------
    def _loop(self, tier: Tier) -> None:
        hs = [h for h in self.handlers if h.tier is tier]
        nxt = {id(h): time.perf_counter() for h in hs}
        while not self._stop.is_set():
            now = time.perf_counter()
            for h in hs:
                if now >= nxt[id(h)]:
                    try:
                        self._invoke(h, *( (self.snapshot.get().get("local"),) if tier is Tier.FAST else (self.snapshot.get(),) ))
                    except TierViolation:
                        h.stats.errors += 1
                    nxt[id(h)] = max(nxt[id(h)] + h.period_s, now)    # no catch-up bursts after a stall
            time.sleep(min(0.0005, min((h.period_s for h in hs), default=0.001) / 4))

    def start(self) -> None:
        self._stop.clear()
        for tier in Tier:
            if any(h.tier is tier for h in self.handlers):
                th = threading.Thread(target=self._loop, args=(tier,), name=f"tier-{tier.value}", daemon=True)
                th.start()
                self._threads.append(th)

    def stop(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=5)
        self._threads.clear()

    def report(self) -> dict[str, dict[str, float]]:
        return {h.name: {"tier": h.tier.value, "calls": h.stats.calls, "overruns": h.stats.overruns, "discarded": h.stats.discarded, "errors": h.stats.errors,
                         "p99_ms": h.stats.p99_s() * 1e3, "mean_ms": (statistics.fmean(h.stats.durations_s) * 1e3 if h.stats.durations_s else 0.0)} for h in self.handlers}
