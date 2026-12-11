"""Layer 3 — packet market: locational prices, congestion rent, settlement and N-1-secure transfers on a bus-level network.

Clearing is a DC optimal power flow (linear program, HiGHS) in PTDF form:
    min  sum_g c_g P_g + VOLL * shed      s.t.  sum(P_g) + sum(shed) = sum(P_d),   |PTDF (inj)| <= F
LMP_i  = lambda + sum_l PTDF_li (mu+_l - mu-_l)      (from the LP duals; verified against re-solving with +1 MW at the bus)
Congestion rent = sum_i LMP_i * served_i - sum_g LMP_bus(g) * P_g = sum_l flow_l * (LMP_to - LMP_from)   (lossless DC identity)
N-1 security: constraint generation with LODFs — solve, find every post-contingency flow above the emergency rating, add the
violated (line, outage) rows, re-solve until none is left. Bridge outages (islanding) are not screened here: use cascade.py.
Transfers (energy packets between two buses): accepted up to the available transfer capability (N-0 or N-1, from PTDF/LODF), priced at
the LMP difference; a packet whose bid is below the transport price is rejected.
Not modelled: losses (DC), reactive power/voltage limits, unit commitment/ramping, market power, phase shifters. Costs and VOLL are
illustrative defaults.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from gridos.l1_twin.powerflow import B_TYPE, BR_STATUS, BR_X, F_BUS, G_BUS, G_STATUS, PD, PG, PMAX, RATE_A, REF, T_BUS, TAP, Network, _idx

BIG = 1e9


def default_costs(net: Network) -> np.ndarray:
    """Deterministic illustrative merit order, 12-60 $/MWh."""
    return np.array([12.0 + 48.0 * (((g * 37 + 11) % 17) / 16.0) for g in range(net.gen.shape[0])])


def gen_limits(net: Network) -> np.ndarray:
    """Effective upper limit: the case's PMAX when real, else 1.5 x the dispatched output (bundled cases carry placeholders)."""
    pg = net.gen[:, PG]
    return np.where(net.gen[:, PMAX] > 1e3, 1.5 * np.maximum(pg, 1.0), np.maximum(net.gen[:, PMAX], pg))


class DCModel:
    def __init__(self, net: Network):
        self.net = net
        self.n, self.m = net.n, net.branch.shape[0]
        ix = _idx(net)
        self.f = np.array([ix[int(b)] for b in net.branch[:, F_BUS]]); self.t = np.array([ix[int(b)] for b in net.branch[:, T_BUS]])
        live = net.branch[:, BR_STATUS] > 0
        tap = np.where(net.branch[:, TAP] == 0, 1.0, net.branch[:, TAP])
        self.b = np.where(live, 1.0 / (net.branch[:, BR_X] * tap), 0.0)
        A = np.zeros((self.m, self.n))
        A[np.arange(self.m), self.f] = 1.0; A[np.arange(self.m), self.t] = -1.0
        B = A.T @ (self.b[:, None] * A)
        self.ref = int(np.where(net.bus[:, B_TYPE] == REF)[0][0])
        keep = [i for i in range(self.n) if i != self.ref]
        X = np.zeros((self.n, self.n))
        X[np.ix_(keep, keep)] = np.linalg.inv(B[np.ix_(keep, keep)])
        self.ptdf = (self.b[:, None] * A) @ X                              # (m, n): MW on branch per MW injected at bus (withdrawn at slack)
        rate = net.branch[:, RATE_A].copy()
        self.rate = np.where(rate > 0, rate, BIG)
        self.live = live
        self.bus_of_gen = np.array([ix[int(g[G_BUS])] for g in net.gen])
        self.ix = ix

    def ptdf_transfer(self, src: int, dst: int) -> np.ndarray:
        return self.ptdf[:, src] - self.ptdf[:, dst]

    def lodf(self) -> np.ndarray:
        """LODF[l, k]: change of flow on l per MW of pre-outage flow on k when k trips. NaN for bridges (islanding) and dead branches."""
        L = np.full((self.m, self.m), np.nan)
        for k in range(self.m):
            if not self.live[k]:
                continue
            d = 1.0 - (self.ptdf[k, self.f[k]] - self.ptdf[k, self.t[k]])
            if abs(d) < 1e-8:
                continue
            L[:, k] = (self.ptdf[:, self.f[k]] - self.ptdf[:, self.t[k]]) / d
            L[k, k] = -1.0
        return L


@dataclass
class MarketResult:
    pg: np.ndarray
    shed: np.ndarray                       # per bus, MW
    lmp: np.ndarray                        # per bus, $/MWh
    flow: np.ndarray                       # per branch, MW (from -> to)
    cost: float
    congested: list
    served: np.ndarray                     # per bus, MW
    contingency_rows: int = 0
    iterations: int = 1
    binding_contingencies: list = field(default_factory=list)
    lambda_energy: float = 0.0

    @property
    def load_payment(self) -> float:
        return float((self.lmp * self.served).sum())


def clear(net: Network, costs: np.ndarray | None = None, n1: bool = False, emergency_factor: float = 1.0, voll: float = 1000.0,
          max_iter: int = 30, demand_scale: float = 1.0, model: DCModel | None = None) -> MarketResult:
    dc = model or DCModel(net)
    c = default_costs(net) if costs is None else np.asarray(costs, float)
    ng, nb, m = net.gen.shape[0], dc.n, dc.m
    on = net.gen[:, G_STATUS] > 0
    pmax = np.where(on, gen_limits(net), 0.0)
    pd = net.bus[:, PD] * demand_scale
    Cg = np.zeros((nb, ng)); Cg[dc.bus_of_gen, np.arange(ng)] = 1.0
    nx = ng + nb                                                   # [P_g | shed_b]
    cost = np.concatenate([c, np.full(nb, voll)])
    bounds = [(0.0, pmax[g]) for g in range(ng)] + [(0.0, pd[b]) for b in range(nb)]
    inj = np.hstack([Cg, np.eye(nb)])                              # injection = inj @ x - pd
    rows_extra: list = []                                          # (row vector over x, rhs) pairs in <= form
    lodf = dc.lodf() if n1 else None
    live_idx = np.where(dc.live)[0]
    A_eq, b_eq = np.ones((1, nx)), np.array([pd.sum()])
    res, it, keys = None, 0, set()
    for it in range(1, max_iter + 1):
        Ab = dc.ptdf @ inj
        rhs0 = dc.rate + dc.ptdf @ pd
        A_ub = np.vstack([Ab[live_idx], -Ab[live_idx]] + [r[0][None, :] for r in rows_extra]) if rows_extra else np.vstack([Ab[live_idx], -Ab[live_idx]])
        b_ub = np.concatenate([rhs0[live_idx], dc.rate[live_idx] - dc.ptdf[live_idx] @ pd] + [np.array([r[1]]) for r in rows_extra])
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(f"market clearing failed: {res.message}")
        x = res.x
        flow = dc.ptdf @ (inj @ x - pd)
        if not n1:
            break
        # screen all N-1 post-contingency flows
        new, worst = [], []
        for k in live_idx:
            if np.isnan(lodf[0, k]):
                continue
            post = flow + lodf[:, k] * flow[k]
            lim = dc.rate * emergency_factor
            for l in live_idx:
                if l == k:
                    continue
                v = abs(post[l]) - lim[l]
                if v > 1e-6:
                    worst.append((v, l, k))
        worst.sort(reverse=True)
        if not worst:
            break
        added = 0
        for v, l, k in worst[:200]:
            sgn = 1.0 if (flow + lodf[:, k] * flow[k])[l] >= 0 else -1.0
            if (l, k, sgn) in keys:
                continue
            keys.add((l, k, sgn))
            coeff = dc.ptdf[l] + lodf[l, k] * dc.ptdf[k]
            rows_extra.append((sgn * coeff @ inj, dc.rate[l] * emergency_factor + sgn * coeff @ pd, l, k, sgn, coeff))
            added += 1
        if added == 0:
            break
    # duals -> LMP
    nL = len(live_idx)
    lam = float(res.eqlin.marginals[0])
    mu = res.ineqlin.marginals
    lmp = np.full(nb, lam)
    lmp += dc.ptdf[live_idx].T @ mu[:nL] - dc.ptdf[live_idx].T @ mu[nL:2 * nL]
    for j, r in enumerate(rows_extra):                              # contingency rows: d(rhs)/d(pd_i) = sgn * coeff_i
        lmp += r[4] * r[5] * mu[2 * nL + j]
    pg = x[:ng]; shed = x[ng:]
    served = pd - shed
    cong = [int(l) for l in live_idx if abs(abs(flow[l]) - dc.rate[l]) < 1e-6]
    binding = sorted({(r[2], r[3]) for j, r in enumerate(rows_extra) if abs(mu[2 * nL + j]) > 1e-9})
    return MarketResult(pg, shed, lmp, flow, float(res.fun), cong, served, len(rows_extra), it, binding, lam)


# ---- settlement -------------------------------------------------------------------------------------------------------------
def settle(net: Network, r: MarketResult, hours: float = 1.0, model: DCModel | None = None) -> dict:
    dc = model or DCModel(net)
    gen_rev = float((r.lmp[dc.bus_of_gen] * r.pg).sum()) * hours
    load_pay = float((r.lmp * r.served).sum()) * hours
    rent_lines = float(sum(r.flow[l] * (r.lmp[dc.t[l]] - r.lmp[dc.f[l]]) for l in range(dc.m) if dc.live[l])) * hours
    gen_cost = float((default_costs(net) * r.pg).sum()) * hours
    return {"hours": hours, "generator_revenue": gen_rev, "load_payment": load_pay, "congestion_rent": load_pay - gen_rev,
            "congestion_rent_by_lines": rent_lines, "identity_gap": abs((load_pay - gen_rev) - rent_lines),
            "generator_surplus": gen_rev - gen_cost, "price_min": float(r.lmp.min()), "price_max": float(r.lmp.max()),
            "price_spread": float(r.lmp.max() - r.lmp.min()), "revenue_adequate": bool(load_pay - gen_rev >= -1e-6)}


# ---- transfers (energy packets between buses) -------------------------------------------------------------------------------
@dataclass
class Transfer:
    src_bus: int                            # bus ids as in the case file
    dst_bus: int
    mw: float
    bid_usd_mwh: float = 1e9                # maximum price the sender pays for transport (LMP_dst - LMP_src)
    priority: int = 2                       # lower = served first
    name: str = ""


def available_transfer_capability(net: Network, r: MarketResult, src_bus: int, dst_bus: int, n1: bool = True,
                                  emergency_factor: float = 1.0, model: DCModel | None = None) -> dict:
    dc = model or DCModel(net)
    s, d = dc.ix[src_bus], dc.ix[dst_bus]
    tp = dc.ptdf_transfer(s, d)
    live = np.where(dc.live)[0]
    atc0 = BIG
    for l in live:
        if abs(tp[l]) > 1e-9:
            room = (dc.rate[l] - np.sign(tp[l]) * r.flow[l]) / abs(tp[l])
            atc0 = min(atc0, max(room, 0.0))
    out = {"atc_n0_mw": float(atc0), "atc_n1_mw": float(atc0), "limiting": None}
    if n1:
        lodf = dc.lodf(); atc1 = atc0; lim = None
        for k in live:
            if np.isnan(lodf[0, k]):
                continue
            post = r.flow + lodf[:, k] * r.flow[k]
            dtp = tp + lodf[:, k] * tp[k]
            for l in live:
                if l == k or abs(dtp[l]) < 1e-9:
                    continue
                room = (dc.rate[l] * emergency_factor - np.sign(dtp[l]) * post[l]) / abs(dtp[l])
                if room < atc1:
                    atc1, lim = max(room, 0.0), (int(l), int(k))
        out.update(atc_n1_mw=float(atc1), limiting=lim)
    return out


def clear_transfers(net: Network, r: MarketResult, transfers: list[Transfer], n1: bool = True, model: DCModel | None = None) -> dict:
    """Priority order; each accepted MW uses up transfer capability on the flows left by earlier ones."""
    dc = model or DCModel(net)
    cur = MarketResult(r.pg, r.shed, r.lmp, r.flow.copy(), r.cost, r.congested, r.served)
    out = []
    for tr in sorted(transfers, key=lambda x: x.priority):
        s, d = dc.ix[tr.src_bus], dc.ix[tr.dst_bus]
        price = float(r.lmp[d] - r.lmp[s])
        atc = available_transfer_capability(net, cur, tr.src_bus, tr.dst_bus, n1, model=dc)
        cap = atc["atc_n1_mw"] if n1 else atc["atc_n0_mw"]
        if price > tr.bid_usd_mwh:
            out.append({"name": tr.name, "requested_mw": tr.mw, "accepted_mw": 0.0, "price_usd_mwh": price, "reason": "bid below transport price"}); continue
        acc = float(min(tr.mw, cap))
        cur.flow = cur.flow + acc * dc.ptdf_transfer(s, d)
        out.append({"name": tr.name, "requested_mw": tr.mw, "accepted_mw": acc, "price_usd_mwh": price, "charge_usd_per_h": acc * price,
                    "reason": "" if acc >= tr.mw - 1e-9 else f"limited by {'N-1 ' if n1 else ''}transfer capability", "limiting": atc["limiting"]})
    return {"transfers": out, "final_flow": cur.flow, "congestion_rent_transfers": float(sum(o.get("charge_usd_per_h", 0.0) for o in out))}


from dataclasses import dataclass as _dataclass  # noqa: E402


# ---------------------------------------------------------------- EU pack: negative-price absorption by electrolysers, heat pumps and EV fleets
@_dataclass
class FlexLoad:
    name: str
    p_max_mw: float
    e_day_max_mwh: float                 # energy the asset can usefully absorb in the horizon (tank, thermal store, fleet need)
    value_per_mwh: float                 # what the energy is worth to the owner (H2 value, avoided gas, avoided charging cost)
    p_min_mw: float = 0.0


def negative_price_dispatch(price: list, assets: list, dt_h: float = 1.0, redispatch_credit: list | None = None) -> dict:
    """Greedy-by-value dispatch: in each interval an asset runs at p_max when (value + redispatch_credit - price) > 0, i.e. at price <= 0 every asset with positive value
    runs (and is paid to). Daily energy caps are filled in order of the best margin. ``redispatch_credit`` (EUR/MWh) is the TSO's payment for absorbing in a congested zone."""
    T = len(price)
    credit = [0.0] * T if redispatch_credit is None else list(redispatch_credit)
    plan = {a.name: np.zeros(T) for a in assets}
    margin = [(a.value_per_mwh + credit[t] - price[t], t, a) for t in range(T) for a in assets]
    left = {a.name: a.e_day_max_mwh for a in assets}
    for m, t, a in sorted(margin, key=lambda x: -x[0]):
        if m <= 0:
            break
        e = min(a.p_max_mw * dt_h, left[a.name])
        if e > 0:
            plan[a.name][t] = e / dt_h
            left[a.name] -= e
    income = float(sum(((credit[t] - price[t]) * plan[a.name][t] * dt_h) for a in assets for t in range(T)))
    value = float(sum(a.value_per_mwh * plan[a.name].sum() * dt_h for a in assets))
    return {"plan_mw": plan, "energy_mwh": {k: float(v.sum() * dt_h) for k, v in plan.items()}, "market_income": income, "asset_value": value,
            "negative_hours_used": int(sum(1 for t in range(T) if price[t] <= 0 and any(plan[a.name][t] > 0 for a in assets)))}


# ---------------------------------------------------------------- EU pack: redispatch-aware absorption
def redispatch_absorb(price: list, redispatch_down_mw: list, assets: list, dt_h: float = 1.0, credit_eur_mwh: float = 40.0) -> dict:
    """When the TSO issues a down-redispatch need (MW of surplus to remove in a zone), flexible loads in that zone that absorb it earn ``credit_eur_mwh`` on top of the (possibly
    negative) wholesale price. In an interval with a stated need, total absorption is scaled down to that need (loads never over-consume the TSO's request); without a need only
    the wholesale price drives them. Uses ``surplus_sinks.negative_price_dispatch``; income and value are recomputed after the cap."""
    need = np.asarray(redispatch_down_mw, float)
    credit = [credit_eur_mwh if d > 0 else 0.0 for d in need]
    r = negative_price_dispatch(price, assets, dt_h, credit)
    tot = np.sum(list(r["plan_mw"].values()), axis=0)
    scale = np.where((need > 0) & (tot > need), need / np.maximum(tot, 1e-12), 1.0)
    r["plan_mw"] = {k: v * scale for k, v in r["plan_mw"].items()}
    T = len(price)
    r["energy_mwh"] = {k: float(v.sum() * dt_h) for k, v in r["plan_mw"].items()}
    r["market_income"] = float(sum((credit[t] - price[t]) * r["plan_mw"][a.name][t] * dt_h for a in assets for t in range(T)))
    r["asset_value"] = float(sum(a.value_per_mwh * r["plan_mw"][a.name].sum() * dt_h for a in assets))
    r["absorbed_vs_need_mwh"] = float(np.minimum(tot * scale, np.where(need > 0, need, np.inf)).sum() * dt_h)
    return r
