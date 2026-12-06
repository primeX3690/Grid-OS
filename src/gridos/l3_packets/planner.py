"""Layer 3 — turns area surpluses/deficits into energy packets."""
from __future__ import annotations

from gridos.common.types import EnergyPacket, Priority
from gridos.l1_twin.grid import GridTwin


def balances(twin: GridTwin, reserve_frac: float = 0.10):
    """Return (surplus, deficit, green_surplus) in MW per area from available capacity."""
    surplus, deficit, green = {}, {}, {}
    for n, a in twin.areas.items():
        cap = sum((g.p_max * g.avail if not g.synchronous else g.p_max) for g in a.generators if g.online)
        cap += sum(b.p_max for b in a.batteries) * 0.0  # storage handled by L4, not by transfers
        load = a.nominal_load_mw
        margin = cap * (1 - reserve_frac) - load
        if margin >= 0:
            surplus[n] = margin
            gcap = sum((g.p_max * g.avail if not g.synchronous else g.p_max) for g in a.generators
                       if g.online and g.kind.renewable)
            green[n] = min(margin, gcap)
        else:
            deficit[n] = -margin
    return surplus, deficit, green


def plan_packets_from_balances(router, surplus: dict, deficit: dict, now_s: float = 0.0, duration_s: float = 900.0,
                               priority: Priority = Priority.NORMAL) -> list[EnergyPacket]:
    """Match deficits to the best-efficiency reachable surplus (works on plain dicts, e.g. numbers read from the ledger)."""
    packets: list[EnergyPacket] = []
    left = dict(surplus)
    for dst, need in sorted(deficit.items(), key=lambda kv: -kv[1]):
        ranked = []
        for src, s in left.items():
            path = router._path(src, dst, router.cap, {k: 0.0 for k in router.cap})
            if path:
                eff = 1.0
                for e in zip(path, path[1:]):
                    eff *= router.eff[e]
                ranked.append((eff, src))
        for eff, src in sorted(ranked, reverse=True):
            if need <= 1e-6:
                break
            take = min(need, left[src] * eff)
            if take <= 1e-6:
                continue
            packets.append(EnergyPacket(src, dst, take, duration_s, priority, now_s))
            left[src] -= take / eff
            need -= take
    return packets


def plan_packets(twin: GridTwin, router, now_s: float = 0.0, duration_s: float = 900.0,
                 priority: Priority = Priority.NORMAL, reserve_frac: float = 0.10) -> list[EnergyPacket]:
    surplus, deficit, _ = balances(twin, reserve_frac)
    return plan_packets_from_balances(router, surplus, deficit, now_s, duration_s, priority)
