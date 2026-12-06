"""Phase balancing of a distribution transformer (design note: 62 A / 45 A / 71 A, move sub-loads to the lighter phase).

What can and cannot be done: only loads that sit behind a controllable phase selector (a static/electromechanical transfer switch at the consumer
or the DT's LV panel) can be moved. A hooked ("kundi") load is not controllable and is not moved; it is DETECTED by a per-phase energy balance
(feeder-phase meter vs the consumer meters on that phase). Without phase-selector hardware at the transformer the right output is an alert, not a
switch command; the note's "from the substation panel" cannot reach the LV side.
Metrics: current unbalance (max deviation from the mean / mean), neutral current from the phasors (120 degrees, same pf), copper loss relative to the
balanced case. Optimiser: greedy move of the biggest movable load that lowers the maximum phase current, then pairwise swaps, within a move budget and a
minimum dwell time per load (a switch that flips every second wears out and flickers the consumer).
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass


@dataclass
class Load:
    name: str
    amps: float
    phase: int                      # 0, 1, 2
    movable: bool = True
    last_move_s: float = -1e9


def phase_currents(loads: list[Load]) -> list[float]:
    i = [0.0, 0.0, 0.0]
    for l in loads:
        i[l.phase] += l.amps
    return i


def unbalance_pct(i: list[float]) -> float:
    m = sum(i) / 3.0
    return 0.0 if m == 0 else 100.0 * max(abs(x - m) for x in i) / m


def neutral_current(i: list[float]) -> float:
    a = cmath.exp(2j * math.pi / 3)
    return abs(i[0] + i[1] * a ** 2 + i[2] * a)


def copper_loss_factor(i: list[float], rn_over_r: float = 1.5) -> float:
    """(sum I^2 + (Rn/R) In^2) relative to the balanced case with the same mean current (>= 1)."""
    m = sum(i) / 3.0
    bal = 3.0 * m * m
    if bal == 0:
        return 1.0
    return (sum(x * x for x in i) + rn_over_r * neutral_current(i) ** 2) / bal


def balance(loads: list[Load], now_s: float = 0.0, max_moves: int = 4, min_dwell_s: float = 900.0) -> dict:
    """Exhaustive search over the movable loads (<= 10: 3^10 assignments) for the assignment with the lowest max-phase deviation that uses at most
    ``max_moves`` switch operations; loads inside their dwell time count as fixed. Above 10 movable loads, a greedy move/swap pass is used."""
    import itertools
    before = phase_currents(loads)
    mov = [l for l in loads if l.movable and now_s - l.last_move_s >= min_dwell_s]
    fixed = [0.0, 0.0, 0.0]
    for l in loads:
        if l not in mov:
            fixed[l.phase] += l.amps
    best = None
    if len(mov) <= 10:
        for assign in itertools.product(range(3), repeat=len(mov)):
            nmoves = sum(1 for l, a in zip(mov, assign) if l.phase != a)
            if nmoves > max_moves:
                continue
            cur = fixed[:]
            for l, a in zip(mov, assign):
                cur[a] += l.amps
            key = (round(unbalance_pct(cur), 9), nmoves)
            if best is None or key < best[0]:
                best = (key, assign)
        assign = best[1] if best else tuple(l.phase for l in mov)
    else:
        assign = [l.phase for l in mov]
        for _ in range(max_moves):
            cur = fixed[:]
            for l, a in zip(mov, assign):
                cur[a] += l.amps
            hi = max(range(3), key=lambda p: cur[p]); lo = min(range(3), key=lambda p: cur[p])
            cand = [(i, l) for i, (l, a) in enumerate(zip(mov, assign)) if a == hi]
            pick = None
            for i, l in cand:
                t = cur[:]; t[hi] -= l.amps; t[lo] += l.amps
                if max(t) < max(cur) - 1e-9 and (pick is None or max(t) < pick[0]):
                    pick = (max(t), i)
            if pick is None:
                break
            assign[pick[1]] = lo
        assign = tuple(assign)
    moves = []
    for l, a in zip(mov, assign):
        if l.phase != a:
            moves.append((l.name, l.phase, a)); l.phase = a; l.last_move_s = now_s
    after = phase_currents(loads)
    immov = [0.0, 0.0, 0.0]
    for l in loads:
        if not l.movable:
            immov[l.phase] += l.amps
    return {"before": before, "after": after, "moves": moves, "unbalance_before_pct": unbalance_pct(before), "unbalance_after_pct": unbalance_pct(after),
            "neutral_before_a": neutral_current(before), "neutral_after_a": neutral_current(after),
            "loss_factor_before": copper_loss_factor(before), "loss_factor_after": copper_loss_factor(after), "immovable_by_phase_a": immov,
            "limit": "remaining imbalance comes from loads that cannot be moved" if unbalance_pct(after) > 10 and sum(immov) > 0 else ""}


def phase_theft_screen(feeder_phase_kwh: list[float], consumer_phase_kwh: list[float], loss_frac: float = 0.03, meter_err: float = 0.01, k: float = 3.0) -> list[dict]:
    """Per-phase balance: feeder-phase energy vs the sum of consumers on that phase. A phase whose unexplained share exceeds k x the error budget is flagged."""
    out = []
    for p, (f, c) in enumerate(zip(feeder_phase_kwh, consumer_phase_kwh)):
        unexplained = f - c - loss_frac * f
        budget = meter_err * math.sqrt(f * f + c * c)
        out.append({"phase": "RYB"[p], "unexplained_kwh": unexplained, "budget_kwh": budget, "flag": unexplained > k * budget})
    return out
