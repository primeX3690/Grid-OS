"""Layer 4 — black-start as an explicit finite-state model: exhaustive model checking + trace conformance.

BlackStartOrchestrator is a procedural loop. This module states its *discrete* control logic as a transition system and checks it:
  * `AbstractModel` — the guards of the orchestrator (stability, capacity cover 0.92, renewable share cap, handover thresholds,
    priority-ordered pickup) over discrete state (phase, synchronised units, reconnected renewables, loads picked up, handover step,
    stability). Time, frequency and the 'instantly covered' test are environment non-determinism (an over-approximation: whatever
    holds here holds for every timing the real loop can produce).
  * `model_check()` — breadth-first exploration of every reachable state; invariants on states and transitions (safety), the
    stalled states (no enabled transition, not COMPLETE) and the 'COMPLETE still reachable' check (AG EF) with a shortest trace.
    Safety must hold for every system; liveness (no stalled/stuck state) is only promised for adequate capacity, see `is_adequate`.
  * `check_trace()` — a real run's event list must be a word of the legal event grammar (trace conformance).
The check proves properties of the guards, not of the continuous dynamics (frequency/ROCOF are covered by simulation tests).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto

# ---- event grammar ---------------------------------------------------------------------------------------------------------
LEGAL_AFTER = {
    "START": {"ASSESS"},
    "ASSESS": {"ENERGIZE", "FAIL"},
    "ENERGIZE": {"CRANK", "PICKUP", "RENEWABLE", "HANDOVER", "COMPLETE"},
    "CRANK": {"CRANK", "PICKUP", "RENEWABLE", "HANDOVER", "COMPLETE"},
    "PICKUP": {"CRANK", "PICKUP", "RENEWABLE", "HANDOVER", "COMPLETE"},
    "RENEWABLE": {"CRANK", "PICKUP", "RENEWABLE", "HANDOVER", "COMPLETE"},
    "HANDOVER": {"CRANK", "PICKUP", "RENEWABLE", "HANDOVER", "COMPLETE"},
    "COMPLETE": set(), "FAIL": set(),
}


def check_trace(events: list, loads_in_order: list | None = None, max_handovers: int = 2) -> list[str]:
    """Violations of the legal event grammar for a BlackStartReport.events list [(t, phase, detail)]. [] = conforms.
    `loads_in_order`: optional [(name, priority_int, mw)] — pickups must follow (priority, -mw) order."""
    bad, prev, t_prev, handovers = [], "START", -1e9, 0
    picked = []
    for t, ph, detail in events:
        if ph not in LEGAL_AFTER:
            bad.append(f"unknown phase {ph}"); continue
        if ph not in LEGAL_AFTER[prev]:
            bad.append(f"illegal transition {prev} -> {ph} at t={t}")
        if t < t_prev - 1e-9:
            bad.append(f"time went backwards at {ph} (t={t} < {t_prev})")
        if ph == "HANDOVER":
            handovers += 1
            if handovers > max_handovers:
                bad.append("more than two HANDOVER events")
            if handovers == 1 and "leaving" not in detail:
                bad.append("first HANDOVER must be the start of the hand-over")
            if handovers == 2 and "grid-following" not in detail:
                bad.append("second HANDOVER must be the completion")
        if ph == "PICKUP":
            picked.append(detail.split(" ")[0])
        if ph == "COMPLETE" and handovers == 1:
            bad.append("COMPLETE in the middle of a hand-over")
        prev, t_prev = ph, t
    if loads_in_order is not None:
        order = [n for n, _, _ in sorted(loads_in_order, key=lambda x: (x[1], -x[2]))]
        if picked != order[:len(picked)]:
            bad.append(f"pickup order {picked} is not the priority order {order[:len(picked)]}")
        if len(set(picked)) != len(picked):
            bad.append("a load was picked up twice")
    return bad


# ---- abstract transition system ---------------------------------------------------------------------------------------------
class Phase(Enum):
    ENERGIZED = auto()
    COMPLETE = auto()
    FAIL = auto()


@dataclass(frozen=True)
class Params:
    sync_mw: tuple                  # p_max of each synchronous unit that must be cranked (the black-start unit, if any, is separate)
    ren_mw: tuple                   # p_max * avail of each renewable unit
    load_mw: tuple                  # loads in pickup order (priority, -mw)
    gfm_pmax: float = 40.0          # grid-forming battery power; 0 = energised by a black-start unit instead
    base_sync_mw: float = 60.0      # the black-start unit that is already online (if gfm_pmax == 0 it is what energises the island)
    cover: float = 0.92
    ren_frac: float = 0.50
    handover_sync_ratio: float = 1.2
    handover_load_ratio: float = 0.85
    spec_cover: float = 0.92             # the SPECIFICATION the invariants check (fixed); the fields above are what the guards use, so
    spec_ren_frac: float = 0.50          # that a mutated guard (a seeded bug) is caught by the unchanged specification
    spec_handover_ratio: float = 1.2
    freeze_pickup_in_handover: bool = True       # the v0.7 orchestrator default; False is the v0.6 behaviour (violates I1, see tests)
    handover_first: bool = True                  # v0.8: before the hand-over, only pick up load the system can still hand over with (<= handover_load_ratio of the
                                                 # capacity); the rest is picked up AFTER the hand-over at the higher cover ratio. False is the v0.7 behaviour that
                                                 # can strand (pickup order fills the 0.85-0.92 capacity band while the battery still forms the grid).

    @classmethod
    def from_area(cls, a) -> "Params":
        loads = sorted(a.loads, key=lambda l: (int(l.priority), -l.p_mw))
        bs = [g for g in a.generators if g.black_start_capable]
        gfm = max((b.p_max for b in a.batteries if b.soc > b.soc_min + 0.1), default=0.0)
        base = None if gfm > 0 or not bs else bs[0]          # a grid-forming battery energises the island and every unit is cranked;
        sync = [g.p_max for g in a.generators if g.synchronous and g is not base]       # otherwise the black-start unit is the source
        ren = [g.p_max * g.avail for g in a.generators if not g.synchronous]
        return cls(tuple(sync), tuple(ren), tuple(l.p_mw for l in loads), gfm, base.p_max if base else 0.0)


# state: (phase, sync_mask, ren_mask, n_picked, handover(0,1,2), stable)
def _caps(p: Params, s):
    ph, sm, rm, k, ho, st = s
    sync = p.base_sync_mw + sum(m for i, m in enumerate(p.sync_mw) if sm >> i & 1)
    ren = sum(m for i, m in enumerate(p.ren_mw) if rm >> i & 1)
    gfm_active = p.gfm_pmax > 0 and ho < 2
    return sync, ren, gfm_active, sum(p.load_mw[:k])


def initial(p: Params):
    return (Phase.ENERGIZED, 0, 0, 0, 0, 0)


def successors(p: Params, s):
    ph, sm, rm, k, ho, st = s
    if ph is not Phase.ENERGIZED:
        return
    sync, ren, gfm_active, load = _caps(p, s)
    for i in range(len(p.sync_mw)):                                    # CRANK: time passes, a unit synchronises
        if not sm >> i & 1:
            yield "CRANK", (ph, sm | 1 << i, rm, k, ho, 0)
    if not st:
        yield "STABILISE", (ph, sm, rm, k, ho, 1)                      # frequency settles inside the band for the hold time
    if st and k < len(p.load_mw) and not (p.freeze_pickup_in_handover and ho == 1):   # PICKUP the head of the priority list ('covered' = environment choice)
        adequacy = sync + ren + (0.8 * p.gfm_pmax if gfm_active else 0.0)
        hf_ok = (not p.handover_first) or ho == 2 or p.gfm_pmax <= 0 or load + p.load_mw[k] <= p.handover_load_ratio * (sync + ren) + 1e-9
        if load + p.load_mw[k] <= p.cover * adequacy and hf_ok:
            yield "PICKUP", (ph, sm, rm, k + 1, ho, 0)
    if st:                                                             # RENEWABLE reconnect
        gfm_mw = p.gfm_pmax if gfm_active else 0.0
        for i, m in enumerate(p.ren_mw):
            if not rm >> i & 1 and ren + m <= p.ren_frac * (sync + gfm_mw) / (1 - p.ren_frac):
                yield "RENEWABLE", (ph, sm, rm | 1 << i, k, ho, 0)
    if p.gfm_pmax > 0 and ho == 0 and st and sync >= p.handover_sync_ratio * p.gfm_pmax and load <= p.handover_load_ratio * (sync + ren):
        yield "HANDOVER_START", (ph, sm, rm, k, 1, st)
    if ho == 1:
        yield "HANDOVER_END", (ph, sm, rm, k, 2, st)
    if k == len(p.load_mw) and st and (ho == 2 or p.gfm_pmax == 0):
        yield "COMPLETE", (Phase.COMPLETE, sm, rm, k, ho, st)


def invariants(p: Params, s) -> list[str]:
    ph, sm, rm, k, ho, st = s
    sync, ren, gfm_active, load = _caps(p, s)
    bad = []
    if k > 0 and load > p.spec_cover * (sync + ren + (0.8 * p.gfm_pmax if gfm_active else 0.0)) + 1e-9:
        bad.append("I1 restored load exceeds the cover factor of available capacity")
    if ho == 2 and not (p.gfm_pmax > 0):
        bad.append("I2 hand-over without a grid-forming battery")
    if ho >= 1 and sync < p.spec_handover_ratio * p.gfm_pmax - 1e-9:
        bad.append("I3 hand-over below the synchronous-capacity ratio")
    if ph is Phase.COMPLETE and (k != len(p.load_mw) or (p.gfm_pmax > 0 and ho != 2)):
        bad.append("I4 COMPLETE before everything is restored and handed over")
    return bad


def transition_ok(p: Params, s, label: str, t) -> list[str]:
    bad = []
    if label == "RENEWABLE":
        sync, ren, gfm_active, _ = _caps(p, s)
        _, ren2, _, _ = _caps(p, t)
        gfm_mw = p.gfm_pmax if gfm_active else 0.0
        if ren2 > p.spec_ren_frac * (sync + gfm_mw) / (1 - p.spec_ren_frac) + 1e-9:
            bad.append("T1 renewable share cap exceeded at reconnection")
    if label == "PICKUP" and not s[5]:
        bad.append("T2 pickup while frequency not stable")
    if label == "PICKUP" and t[3] != s[3] + 1:
        bad.append("T3 pickup out of priority order")
    return bad


def is_adequate(p: Params) -> bool:
    """Capacity sufficient for liveness: all synchronous units can carry the load at the hand-over ratio (0.85) when a battery forms the grid,
    at the cover ratio (0.92) when a black-start unit does."""
    cap = p.base_sync_mw + sum(p.sync_mw)
    if p.gfm_pmax > 0:
        return cap >= p.handover_sync_ratio * p.gfm_pmax and sum(p.load_mw) <= p.handover_load_ratio * cap
    return p.base_sync_mw > 0 and sum(p.load_mw) <= p.cover * cap


def is_adequate_handover_first(p: Params) -> bool:
    """With the handover-first policy the capacity condition is weaker than `is_adequate`: hand over at <= 0.85 of the capacity, then pick up the rest up to 0.92
    (the loads are in a fixed priority order, so the first ones that fit under 0.85 go first; all of them must fit under 0.92)."""
    cap = p.base_sync_mw + sum(p.sync_mw)
    if p.gfm_pmax > 0:
        return cap >= p.handover_sync_ratio * p.gfm_pmax and sum(p.load_mw) <= p.cover * cap
    return p.base_sync_mw > 0 and sum(p.load_mw) <= p.cover * cap


@dataclass
class CheckResult:
    states: int
    transitions: int
    violations: list
    stalled: list                 # reachable states with no enabled transition that are not COMPLETE (restored-but-stuck, or inadequate capacity)
    stuck: list                   # reachable states from which COMPLETE is unreachable
    complete_reachable: bool
    shortest_to_complete: list | None

    @property
    def safe(self) -> bool:
        return not self.violations


def model_check(p: Params, max_states: int = 2_000_000) -> CheckResult:
    s0 = initial(p)
    seen = {s0: None}
    q = deque([s0])
    trans = 0
    viol, dead = [], []
    succ: dict = {}
    rev: dict = {}
    while q:
        s = q.popleft()
        for v in invariants(p, s):
            viol.append((v, _path(seen, s)))
        outs = list(successors(p, s))
        succ[s] = [t for _, t in outs]
        if not outs and s[0] is Phase.ENERGIZED:
            dead.append(_path(seen, s))
        for lab, t in outs:
            trans += 1
            for v in transition_ok(p, s, lab, t):
                viol.append((v, _path(seen, s) + [lab]))
            rev.setdefault(t, []).append(s)
            if t not in seen:
                seen[t] = (s, lab)
                q.append(t)
                if len(seen) > max_states:
                    raise RuntimeError("state space too large")
    goals = [s for s in seen if s[0] is Phase.COMPLETE]
    can = set(goals)
    dq = deque(goals)
    while dq:                                                         # backward reachability: states that can still complete
        t = dq.popleft()
        for s in rev.get(t, []):
            if s not in can:
                can.add(s); dq.append(s)
    stuck = [s for s in seen if s not in can and s[0] is Phase.ENERGIZED]
    path = _path(seen, goals[0]) if goals else None
    return CheckResult(len(seen), trans, viol, dead, stuck, bool(goals), path)


def _path(seen: dict, s) -> list:
    out = []
    while seen[s] is not None:
        s, lab = seen[s]
        out.append(lab)
    return list(reversed(out))
