"""Layer 3 - flexible (non-firm) connection manager.

A connection point has a thermal limit ``export_limit_mw`` (generation into the grid) and ``import_limit_mw`` (load from the grid). FIRM users are always served. NON-FIRM users
connect now, without waiting for reinforcement, and are told every period how much they may use: the headroom left after the firm users.

Allocation modes for the headroom (all keep the point at or below its limit in every period, which the tests check):
* ``lifo``      last in, first off: the newest connection is curtailed first (UK-style principle of access)
* ``pro_rata``  every non-firm user gets the same fraction of its request
* ``priority``  explicit priority numbers, lowest number served first, ties pro-rata

A command is ramp-limited (``max_step_mw``) and held (``min_hold`` periods) so chargers and inverters do not chatter. Energy accounting per user gives the curtailed energy and the
percentage of the request that was lost: the number a developer needs to decide whether a non-firm offer is acceptable. ``reinforcement_avoided_mw`` compares the capacity a firm
connection of everyone would need with the limit actually used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class User:
    name: str
    kind: str                     # "gen" or "load"
    request_mw: np.ndarray        # per period, >= 0 (generation available / load wanted)
    firm: bool = False
    rank: int = 0                 # connection order, larger = newer (LIFO curtails the largest first)
    priority: int = 0             # for mode "priority"


def _alloc(headroom: float, req: dict[str, float], order_key: dict[str, tuple], mode: str) -> dict[str, float]:
    tot = sum(req.values())
    if tot <= headroom + 1e-12:
        return dict(req)
    if headroom <= 0:
        return {k: 0.0 for k in req}
    if mode == "pro_rata":
        f = headroom / tot
        return {k: v * f for k, v in req.items()}
    out = {k: 0.0 for k in req}; left = headroom
    if mode == "lifo":
        for k in sorted(req, key=lambda k: order_key[k], reverse=False):     # oldest (smallest rank) served first
            take = min(req[k], left); out[k] = take; left -= take
        return out
    if mode == "priority":
        groups: dict[int, list[str]] = {}
        for k in req:
            groups.setdefault(order_key[k][0], []).append(k)
        for pr in sorted(groups):
            ks = groups[pr]; need = sum(req[k] for k in ks); give = min(need, left)
            for k in ks:
                out[k] = req[k] * (give / need) if need > 0 else 0.0
            left -= give
        return out
    raise ValueError(mode)


def _trim(want: dict, users: list, excess: float, mode: str) -> None:
    """Reduce non-firm grants by ``excess`` MW: newest first (lifo), highest priority number first, or pro-rata."""
    if mode == "pro_rata":
        tot = sum(want[u.name] for u in users)
        if tot > 0:
            f = max(0.0, 1.0 - excess / tot)
            for u in users:
                want[u.name] *= f
        return
    key = (lambda u: -u.rank) if mode == "lifo" else (lambda u: -u.priority)
    for u in sorted(users, key=key):
        cut = min(want[u.name], excess); want[u.name] -= cut; excess -= cut
        if excess <= 1e-12:
            break


def allocate(users: list[User], export_limit_mw: float, import_limit_mw: float, mode: str = "lifo", max_step_mw: float | None = None, min_hold: int = 1) -> dict:
    T = len(users[0].request_mw)
    grant = {u.name: np.zeros(T) for u in users}
    prev = {u.name: None for u in users}; hold = {u.name: 0 for u in users}
    net = np.zeros(T)
    for t in range(T):
        firm_gen = sum(u.request_mw[t] for u in users if u.firm and u.kind == "gen")
        firm_load = sum(u.request_mw[t] for u in users if u.firm and u.kind == "load")
        # net flow into the grid = gen - load. Non-firm gen uses export headroom, non-firm load uses import headroom (and loads also absorb local generation).
        # Serve loads first with the generation available locally: that is what a connection point physically does.
        nf_gen = {u.name: float(u.request_mw[t]) for u in users if not u.firm and u.kind == "gen"}
        nf_load = {u.name: float(u.request_mw[t]) for u in users if not u.firm and u.kind == "load"}
        key = {u.name: ((u.rank,) if mode == "lifo" else (u.priority,)) for u in users}
        # headroom for generation: export limit + all load that can absorb locally (firm load + non-firm load as granted below, solved by two passes)
        gen_head = export_limit_mw + firm_load - firm_gen
        g = _alloc(max(gen_head, 0.0), nf_gen, key, mode)
        load_head = import_limit_mw + firm_gen + sum(g.values()) - firm_load
        l = _alloc(max(load_head, 0.0), nf_load, key, mode)
        # a load that was curtailed frees nothing for gen (gen already limited by the export side); a granted load may allow more gen: one refinement pass
        gen_head2 = export_limit_mw + firm_load + sum(l.values()) - firm_gen
        g = _alloc(max(gen_head2, 0.0), nf_gen, key, mode)
        want = {**g, **l}
        for name, v in want.items():
            if prev[name] is not None:
                if v < prev[name] - 1e-12:
                    hold[name] = min_hold - 1                                # after a curtailment, hold before increasing again
                elif v > prev[name] + 1e-12:
                    if hold[name] > 0:
                        v = prev[name]; hold[name] -= 1
                    elif max_step_mw is not None:
                        v = min(v, prev[name] + max_step_mw)                 # ramp UP is rate limited; a DOWN command is never delayed
            want[name] = v
        for u in users:
            want[u.name] = float(u.request_mw[t]) if u.firm else want[u.name]
        # final clamp: a rate-limited load can leave export above the limit (it absorbs less than assumed), a rate-limited generator can leave import above its limit.
        gens = [u for u in users if u.kind == "gen"]; loads = [u for u in users if u.kind == "load"]
        gsum = sum(want[u.name] for u in gens); lsum = sum(want[u.name] for u in loads)
        if gsum - lsum > export_limit_mw + 1e-12:
            _trim(want, [u for u in gens if not u.firm], gsum - lsum - export_limit_mw, mode)
        gsum = sum(want[u.name] for u in gens)
        if lsum - gsum > import_limit_mw + 1e-12:
            _trim(want, [u for u in loads if not u.firm], lsum - gsum - import_limit_mw, mode)
        for name, v in want.items():
            grant[name][t] = v; prev[name] = v
        gsum = sum(want[u.name] for u in gens); lsum = sum(want[u.name] for u in loads)
        net[t] = gsum - lsum
    return {"grant": grant, "net_mw": net, "limit_violations": int(np.sum(net > export_limit_mw + 1e-6) + np.sum(-net > import_limit_mw + 1e-6))}


def energy_report(users: list[User], res: dict, dt_h: float = 0.5) -> dict:
    out = {}
    for u in users:
        want = float(u.request_mw.sum() * dt_h); got = float(res["grant"][u.name].sum() * dt_h)
        out[u.name] = {"kind": u.kind, "firm": u.firm, "requested_mwh": want, "granted_mwh": got, "curtailed_mwh": want - got, "curtailed_pct": 100.0 * (want - got) / want if want > 0 else 0.0}
    return out


def reinforcement_avoided_mw(users: list[User], export_limit_mw: float, import_limit_mw: float) -> dict:
    """A firm connection for everybody needs the coincident peak (not the sum of ratings) in each direction."""
    T = len(users[0].request_mw)
    gen = sum(u.request_mw for u in users if u.kind == "gen"); load = sum(u.request_mw for u in users if u.kind == "load")
    need_export = float(max(0.0, np.max(gen - load))); need_import = float(max(0.0, np.max(load - gen)))
    return {"firm_for_all_export_mw": need_export, "firm_for_all_import_mw": need_import,
            "export_capacity_avoided_mw": max(0.0, need_export - export_limit_mw), "import_capacity_avoided_mw": max(0.0, need_import - import_limit_mw)}
