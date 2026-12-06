"""Peer-to-peer energy trading log between microgrid units (design note, Act 7: "localized energy tokens traded to balance local demand").

Physical matching reuses ``l4_ai.p2p.DistributedBalancer`` (push-relabel max-flow: who can feed whom within the links' capacity, no coordinator). This module adds the market layer
on top: each unit declares a surplus with a minimum price and each deficit a maximum price; a trade is accepted only if the buyer's maximum >= the seller's minimum, the price
is the midpoint of the two, and every accepted trade becomes a log entry and an ENERGY TOKEN amount (MWh over the interval, Decimal) with a running settled balance per unit.
The log conserves energy and money: sum of MW sold = sum bought (up to line losses, optional) and sum of payments received = sum paid. Not a tradable instrument and no
regulatory status: it is the accounting an operator would audit.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal

from gridos.l4_ai.p2p import DistributedBalancer


def _d(x) -> Decimal:
    return Decimal(str(round(float(x), 6)))


@dataclass
class Unit:
    name: str
    balance_mw: float           # + surplus, - deficit
    price: float                # surplus: minimum price; deficit: maximum price (currency per MWh)


@dataclass
class Trade:
    seller: str
    buyer: str
    mw: float
    price: float
    tokens_mwh: Decimal
    payment: Decimal


def clear(units: list[Unit], caps: dict, interval_h: float = 0.25, loss_frac: float = 0.0) -> dict:
    bal = {u.name: u.balance_mw for u in units}
    price = {u.name: u.price for u in units}
    res = DistributedBalancer(caps).solve(bal)
    # pair counterparties by price, and accept an amount only if the lines can carry it. Capacity is NET flow per link (|net| <= c): pushing x along a->b lowers a->b by x and raises
    # b->a by x (the residual of a flow network), earlier trades consume shared capacity, and augmenting paths are found by BFS (no circulations), so the log never contains a trade
    # the network cannot physically route
    rem: dict = {}
    for (a_, b_), c in caps.items():
        rem[(a_, b_)] = rem.get((a_, b_), 0.0) + c; rem[(b_, a_)] = rem.get((b_, a_), 0.0) + c
    base_caps = dict(rem)

    def augment(src: str, dst: str, need: float) -> float:
        pushed = 0.0
        while pushed < need - 1e-9:
            parent = {src: None}; queue = [src]
            while queue and dst not in parent:
                u = queue.pop(0)
                for (x, y), c in rem.items():
                    if x == u and c > 1e-12 and y not in parent:
                        parent[y] = u; queue.append(y)
            if dst not in parent:
                break
            path = []; v = dst
            while parent[v] is not None:
                path.append((parent[v], v)); v = parent[v]
            amt = min(min(rem[e] for e in path), need - pushed)
            for (x, y) in path:
                rem[(x, y)] -= amt; rem[(y, x)] += amt
            pushed += amt
        return pushed
    sellers = {u.name: u.balance_mw for u in units if u.balance_mw > 0}; buyers = {u.name: -u.balance_mw for u in units if u.balance_mw < 0}
    trades: list[Trade] = []
    for s in sorted(sellers, key=lambda n: price[n]):                       # cheapest sellers first
        for b in sorted(buyers, key=lambda n: -price[n]):                   # keenest buyers first
            if sellers[s] <= 1e-9 or buyers[b] <= 1e-9 or price[b] < price[s]:
                continue                                                    # buyer will not pay the seller's minimum
            mw = augment(s, b, min(sellers[s], buyers[b]))
            if mw <= 1e-9:
                continue
            p = 0.5 * (price[s] + price[b])
            tokens = (_d(mw) * _d(interval_h)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN)
            pay = (tokens * _d(p)).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
            trades.append(Trade(s, b, mw, p, tokens, pay))
            sellers[s] -= mw; buyers[b] -= mw
    paths = {k: float(caps[k] - rem[k] if False else base_caps[k] - rem[k]) for k in caps}          # net flow along each link in its declared direction
    paid: dict[str, Decimal] = {}; received: dict[str, Decimal] = {}
    for t in trades:
        paid[t.buyer] = paid.get(t.buyer, Decimal(0)) + t.payment; received[t.seller] = received.get(t.seller, Decimal(0)) + t.payment
    sold = sum(t.mw for t in trades)
    return {"trades": trades, "matched_physical_mw": res.matched_mw, "traded_mw": sold, "unmet_mw": {k: v for k, v in buyers.items() if v > 1e-9},
            "unused_surplus_mw": {k: v for k, v in sellers.items() if v > 1e-9}, "paid": paid, "received": received, "loss_adjusted_delivered_mw": sold * (1 - loss_frac),
            "rounds": res.rounds, "edge_flow": res.edge_flow, "link_use_mw": paths, "link_caps_mw": {k: v for k, v in caps.items()}}


def format_log(result: dict) -> list[str]:
    return [f"{t.seller:>6} -> {t.buyer:<6} {t.mw:6.2f} MW  {t.tokens_mwh} MWh  @ {t.price:6.2f}  = {t.payment}" for t in result["trades"]]
