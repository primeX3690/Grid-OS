"""Cross-border economic dispatch coupled with the physical network: ONE linear programme minimises generation cost + interconnector tariffs subject to DC power-flow (PTDF) line
limits, so price formation and transmission physics are solved together (not a market first and a feasibility check afterwards). Zonal commercial limits (NTC) can be added on top.
An AC verification loop then runs the real AC power flow on the schedule and, where a line is overloaded by reactive/loss effects the DC model cannot see, tightens that
line's limit and re-clears (up to ``max_rounds``). Prices come from the LP duals: LMP_b = lambda - sum_l (mu+_l - mu-_l) PTDF_lb (energy + congestion; losses are not priced)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from gridos.l1_twin.powerflow import G_STATUS, PD, ac_power_flow
from gridos.l3_packets.market import BIG, DCModel, default_costs, gen_limits


@dataclass
class CoupledResult:
    pg: np.ndarray
    flow: np.ndarray
    lmp: np.ndarray
    zone_price: dict
    border_flow_mw: dict
    tariff_cost: float
    gen_cost: float
    shed: np.ndarray
    ac_rounds: int = 0
    ac_overloads: list = field(default_factory=list)
    ac_converged: bool = True
    total_cost: float = 0.0        # generation + tariffs + value of lost load (a binding NTC shows up as shed MW here, not as cheaper dispatch)


def clear_coupled(net, zones: dict, tariff: dict | None = None, ntc: dict | None = None, costs: np.ndarray | None = None, voll: float = 1000.0, limit_scale: np.ndarray | None = None,
                  model: DCModel | None = None) -> CoupledResult:
    """zones: {name: [bus ids]}; tariff: {(zoneA, zoneB): EUR/MWh charged on flow in either direction on lines joining them}; ntc: {(A, B): MW cap on the net flow A->B (commercial)}."""
    dc = model or DCModel(net)
    c = default_costs(net) if costs is None else np.asarray(costs, float)
    ng, nb, m = net.gen.shape[0], dc.n, dc.m
    on = net.gen[:, G_STATUS] > 0
    pmax = np.where(on, gen_limits(net), 0.0)
    pd = net.bus[:, PD].copy()
    zone_of = {}
    for z, buses in zones.items():
        for b in buses:
            zone_of[dc.ix[int(b)]] = z
    border = {}
    for k in range(m):
        za, zb = zone_of.get(dc.f[k]), zone_of.get(dc.t[k])
        if za is not None and zb is not None and za != zb and dc.live[k]:
            border[k] = (za, zb)
    Cg = np.zeros((nb, ng)); Cg[dc.bus_of_gen, np.arange(ng)] = 1.0
    nbord = len(border)
    # x = [Pg (ng) | shed (nb) | fpos (nbord) | fneg (nbord)]
    nx = ng + nb + 2 * nbord
    cost = np.concatenate([c, np.full(nb, voll), np.zeros(2 * nbord)])
    keys = list(border)
    for j, k in enumerate(keys):
        t = (tariff or {}).get(border[k]) or (tariff or {}).get(border[k][::-1]) or 0.0
        cost[ng + nb + j] = t; cost[ng + nb + nbord + j] = t
    bounds = [(0.0, pmax[g]) for g in range(ng)] + [(0.0, pd[b]) for b in range(nb)] + [(0.0, None)] * (2 * nbord)
    inj = np.hstack([Cg, np.eye(nb), np.zeros((nb, 2 * nbord))])
    rate = dc.rate if limit_scale is None else dc.rate * limit_scale
    live = np.where(dc.live)[0]
    Ab = dc.ptdf @ inj
    rhs = rate + dc.ptdf @ pd
    A_ub = np.vstack([Ab[live], -Ab[live]]); b_ub = np.concatenate([rhs[live], rate[live] - dc.ptdf[live] @ pd])
    A_ub_rows, b_ub_rows = [A_ub], [b_ub]
    A_eq = [np.concatenate([np.ones(ng + nb), np.zeros(2 * nbord)])]; b_eq = [pd.sum()]
    for j, k in enumerate(keys):                     # flow_k = fpos - fneg
        row = Ab[k].copy(); row[ng + nb + j] -= 1.0; row[ng + nb + nbord + j] += 1.0
        A_eq.append(row); b_eq.append(float(dc.ptdf[k] @ pd))
    for (a, b), cap in (ntc or {}).items():          # net flow a->b on border lines <= cap
        row = np.zeros(nx); sgn_rhs = 0.0
        for j, k in enumerate(keys):
            za, zb = border[k]
            if (za, zb) == (a, b):
                row += Ab[k]; sgn_rhs += float(dc.ptdf[k] @ pd)
            elif (zb, za) == (a, b):
                row -= Ab[k]; sgn_rhs -= float(dc.ptdf[k] @ pd)
        A_ub_rows.append(row[None, :]); b_ub_rows.append(np.array([cap + sgn_rhs]))
    res = linprog(cost, A_ub=np.vstack(A_ub_rows), b_ub=np.concatenate(b_ub_rows), A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"coupled clearing failed: {res.message}")
    x = res.x
    pg, shed = x[:ng], x[ng:ng + nb]
    flow = dc.ptdf @ (inj @ x - pd)
    lam = float(res.eqlin.marginals[0])
    mu = res.ineqlin.marginals
    nl = len(live)
    cong = np.zeros(m)
    cong[live] = mu[:nl] - mu[nl:2 * nl]             # HiGHS marginals are <= 0 for <= rows: d(cost)/d(limit)
    lmp = lam + dc.ptdf.T @ cong                     # LMP_b = lambda + sum_l PTDF_lb (marg_up_l - marg_lo_l)
    zone_price = {z: float(np.mean([lmp[dc.ix[int(b)]] for b in bs])) for z, bs in zones.items()}
    bflow = {}
    for k, (a, b) in border.items():
        bflow[(a, b)] = bflow.get((a, b), 0.0) + float(flow[k])
    tcost = float(sum(cost[ng + nb + j] * (x[ng + nb + j] + x[ng + nb + nbord + j]) for j in range(nbord)))
    out = CoupledResult(pg, flow, lmp, zone_price, bflow, tcost, float(c @ pg), shed)
    out.total_cost = float(res.fun)
    return out


def clear_with_ac_check(net, zones: dict, tariff=None, ntc=None, costs=None, max_rounds: int = 4, tighten: float = 0.9, loading_limit: float = 1.0) -> CoupledResult:
    """Coupled DC clearing + AC verification: overloaded lines (AC MVA > limit) get their DC limit scaled down and the market is re-cleared."""
    dc = DCModel(net)
    scale = np.ones(dc.m)
    r = None
    for rnd in range(1, max_rounds + 1):
        r = clear_coupled(net, zones, tariff, ntc, costs, limit_scale=scale, model=dc)
        n2 = net.copy()
        n2.gen[:, 1] = r.pg
        try:
            pf = ac_power_flow(n2)
        except Exception:
            r.ac_rounds, r.ac_converged = rnd, False
            return r
        mva = np.hypot(pf.p_from, pf.q_from)
        over = [k for k in range(dc.m) if dc.live[k] and dc.rate[k] < BIG / 2 and mva[k] > dc.rate[k] * loading_limit * (1 + 1e-6)]
        r.ac_rounds, r.ac_overloads = rnd, over
        if not over:
            return r
        for k in over:
            scale[k] *= min(tighten, dc.rate[k] * loading_limit / mva[k])
    return r
