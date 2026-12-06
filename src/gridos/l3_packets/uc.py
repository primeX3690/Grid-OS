"""Layer 3 — multi-period unit commitment (UC) with ramping on the bus-level DC network.

`market.clear` is a single-period economic dispatch: it can move any unit anywhere between 0 and Pmax in one interval, which no coal or gas unit can
do. This module adds the missing time coupling (MILP, HiGHS):
  variables   P[g,t] output, u[g,t] on/off, v[g,t] start-up, w[g,t] shut-down, shed[b,t] load shed
  objective   sum  c_g P dt  +  noload_g u dt  +  startup_g v  +  VOLL shed dt
  constraints Pmin u <= P <= Pmax u;  u_t - u_{t-1} = v_t - w_t;  minimum up / down time;
              ramp up   P_t - P_{t-1} <= RU u_{t-1} + SU v_t     ramp down  P_{t-1} - P_t <= RD u_t + SD w_t   (SU = max(Pmin, RU), SD = max(Pmin, RD))
              energy balance per period;  spinning reserve  sum(Pmax u - P) >= R_t;  network |PTDF inj| <= rating (and optionally every N-1 post-contingency
              flow <= emergency rating) per period, added by constraint generation (lazy rows) until none is violated.
Prices: the commitment is fixed at the MILP optimum and the multi-period dispatch is re-solved as an LP; the LMP of (bus, period) is the dual of the
balance row plus the network rows, so ramp scarcity shows up as a price (ramp-induced price spikes before a demand surge). Make-whole uplift =
sum over units of max(0, start-up + no-load + energy cost - revenue): the cost of commitment that LMP does not pay (convex-hull pricing is not attempted).
Ramp-rate input follows the area data: 1-3 % of Pmax per minute for coal, up to 10 % per minute for hydro/gas (`unit_types`).
Limits: DC network (no losses/voltage), single fuel, no emissions constraint, no hydro cascades or storage, no stochastic reserve sizing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix, csr_matrix

from gridos.l1_twin.powerflow import PD, Network
from .market import DCModel, default_costs, gen_limits


@dataclass
class UnitParams:
    pmin: float
    pmax: float
    ramp_up: float                    # MW per period
    ramp_down: float
    min_up: int = 1                   # periods
    min_down: int = 1
    startup_cost: float = 0.0         # $
    noload_cost: float = 0.0          # $/h
    cost: float = 20.0                # $/MWh
    kind: str = "coal"
    u0: int = 1                       # initial status
    p0: float = 0.0                   # initial output
    t_in_state: int = 10_000          # periods already spent in u0 (for min up/down carry-over); large = no carry-over


# ramp %Pmax/min, pmin frac, min up h, min down h, startup $/MW, noload $/MWh per MW
UNIT_TYPES = {"coal": (2.0, 0.40, 8, 6, 60.0, 4.0), "gas": (10.0, 0.25, 2, 1, 25.0, 2.0), "hydro": (10.0, 0.0, 0, 0, 0.0, 0.0)}


def unit_types(net: Network, costs: np.ndarray | None = None, dt_h: float = 0.25, kind_by_rank: tuple = ("coal", "gas", "hydro"),
               kinds: list | None = None) -> list[UnitParams]:
    """Assign types by merit-order thirds: cheapest third coal (slow ramp), middle gas, dearest hydro-like fast peakers. Parameters from UNIT_TYPES."""
    c = default_costs(net) if costs is None else np.asarray(costs, float)
    lim = gen_limits(net)
    order = np.argsort(c)
    if kinds is None:
        kinds = [None] * len(c)
        for rank, g in enumerate(order):
            kinds[g] = kind_by_rank[min(2, 3 * rank // len(c))]
    out = []
    for g in range(len(c)):
        ramp, pminf, mu, md, su, nl = UNIT_TYPES[kinds[g]]
        pmax = float(lim[g])
        per = ramp / 100.0 * 60.0 * dt_h * pmax
        out.append(UnitParams(pmin=pminf * pmax, pmax=pmax, ramp_up=per, ramp_down=per, min_up=int(round(mu / dt_h)), min_down=int(round(md / dt_h)),
                              startup_cost=su * pmax, noload_cost=nl * pmax * 0.1, cost=float(c[g]), kind=kinds[g]))
    return out


def initial_state(net: Network, units: list[UnitParams], demand_scale0: float, model: DCModel | None = None) -> None:
    """Set u0/p0 of every unit from the single-period economic dispatch at the first period's demand (what the system was doing before the horizon)."""
    from .market import clear
    pg = clear(net, np.array([u.cost for u in units]), demand_scale=float(demand_scale0), model=model).pg
    for u, p in zip(units, pg):
        u.u0 = int(p > 1e-6)
        u.p0 = float(max(p, u.pmin)) if u.u0 else 0.0


@dataclass
class UCResult:
    p: np.ndarray                     # (T, G)
    u: np.ndarray
    v: np.ndarray
    shed: np.ndarray                  # (T, nb)
    cost: float
    lmp: np.ndarray | None = None     # (T, nb)
    flow: np.ndarray | None = None    # (T, m)
    status: str = ""
    gap: float = 0.0
    rows_added: int = 0
    iterations: int = 0
    uplift: dict = field(default_factory=dict)
    demand: np.ndarray | None = None
    info: dict = field(default_factory=dict)


class _Rows:
    def __init__(self, ncol: int):
        self.r, self.c, self.v, self.lo, self.hi, self.n, self.ncol = [], [], [], [], [], 0, ncol

    def add(self, cols, vals, lo, hi):
        self.r.extend([self.n] * len(cols)); self.c.extend(cols); self.v.extend(vals); self.lo.append(lo); self.hi.append(hi); self.n += 1

    def matrix(self):
        return csr_matrix(coo_matrix((self.v, (self.r, self.c)), shape=(self.n, self.ncol)))


def _ramp_rows(rows: _Rows, T: int, units: list[UnitParams], iP, iu, iv, iw) -> None:
    for g, up in enumerate(units):
        su, sd = max(up.pmin, up.ramp_up), max(up.pmin, up.ramp_down)
        p_prev, u_prev = up.p0 * up.u0, float(up.u0)
        # t = 0 against the initial state
        rows.add([iP(g, 0), iv(g, 0)], [1.0, -su], -np.inf, p_prev + up.ramp_up * u_prev)
        rows.add([iP(g, 0), iu(g, 0), iw(g, 0)], [-1.0, -up.ramp_down, -sd], -np.inf, -p_prev)
        for t in range(1, T):
            rows.add([iP(g, t), iP(g, t - 1), iu(g, t - 1), iv(g, t)], [1.0, -1.0, -up.ramp_up, -su], -np.inf, 0.0)
            rows.add([iP(g, t - 1), iP(g, t), iu(g, t), iw(g, t)], [1.0, -1.0, -up.ramp_down, -sd], -np.inf, 0.0)


def _check_flows(dc: DCModel, flow_t: np.ndarray, n1: bool, lodf, emergency: float, tol: float = 1e-6):
    """Violations at one period: list of (line l, contingency k or None, sign, coefficient-over-buses)."""
    live = np.where(dc.live)[0]
    out = []
    for l in live:
        if abs(flow_t[l]) > dc.rate[l] + tol:
            out.append((int(l), None, 1.0 if flow_t[l] > 0 else -1.0, dc.ptdf[l], dc.rate[l]))
    if n1:
        for k in live:
            if np.isnan(lodf[0, k]):
                continue
            post = flow_t + lodf[:, k] * flow_t[k]
            for l in live:
                if l != k and abs(post[l]) > dc.rate[l] * emergency + tol:
                    out.append((int(l), int(k), 1.0 if post[l] > 0 else -1.0, dc.ptdf[l] + lodf[l, k] * dc.ptdf[k], dc.rate[l] * emergency))
    return out


def commit(net: Network, demand_scale: np.ndarray, units: list[UnitParams] | None = None, dt_h: float = 0.25, voll: float = 1000.0,
           reserve_frac: float = 0.05, n1: bool = False, emergency: float = 1.0, ramping: bool = True, relax_commitment: bool = False,
           mip_gap: float = 1e-4, time_limit_s: float = 120.0, max_cut_iter: int = 12, fixed_u: np.ndarray | None = None, model: DCModel | None = None,
           price: bool = True, init_cuts: list | None = None, warm_lp: bool = False) -> UCResult:
    """Solve the multi-period UC. `demand_scale[t]` multiplies the case's bus loads in period t. `ramping=False` removes the ramp rows (for contrast)."""
    dc = model or DCModel(net)
    units = units or unit_types(net, dt_h=dt_h)
    T, G, nb = len(demand_scale), len(units), dc.n
    pd0 = net.bus[:, PD].copy()
    load_buses = np.where(pd0 > 0)[0]
    nl = len(load_buses)
    bus_g = dc.bus_of_gen
    nP, nU = T * G, T * G
    base = {"P": 0, "u": nP, "v": nP + nU, "w": nP + 2 * nU, "s": nP + 3 * nU}
    ncol = base["s"] + T * nl
    iP = lambda g, t: base["P"] + t * G + g
    iu = lambda g, t: base["u"] + t * G + g
    iv = lambda g, t: base["v"] + t * G + g
    iw = lambda g, t: base["w"] + t * G + g
    isn = lambda j, t: base["s"] + t * nl + j

    cost = np.zeros(ncol)
    lb, ub = np.zeros(ncol), np.zeros(ncol)
    integrality = np.zeros(ncol)
    for t in range(T):
        pd_t = pd0 * demand_scale[t]
        for g, up in enumerate(units):
            cost[iP(g, t)] = up.cost * dt_h
            cost[iu(g, t)] = up.noload_cost * dt_h
            cost[iv(g, t)] = up.startup_cost
            ub[iP(g, t)] = up.pmax
            ub[iu(g, t)] = ub[iv(g, t)] = ub[iw(g, t)] = 1.0
            integrality[[iu(g, t), iv(g, t), iw(g, t)]] = 0 if relax_commitment else 1
        for j, b in enumerate(load_buses):
            cost[isn(j, t)] = voll * dt_h
            ub[isn(j, t)] = pd_t[b]
    rows = _Rows(ncol)
    for t in range(T):
        for g, up in enumerate(units):
            rows.add([iP(g, t), iu(g, t)], [1.0, -up.pmax], -np.inf, 0.0)          # P <= Pmax u
            rows.add([iP(g, t), iu(g, t)], [1.0, -up.pmin], 0.0, np.inf)           # P >= Pmin u
            prev = [(iu(g, t - 1), -1.0)] if t > 0 else []
            rhs = float(up.u0) if t == 0 else 0.0
            rows.add([iu(g, t), iv(g, t), iw(g, t)] + [c for c, _ in prev], [1.0, -1.0, 1.0] + [v for _, v in prev], rhs if t == 0 else 0.0, rhs if t == 0 else 0.0)
            # minimum up / down
            if up.min_up > 1:
                cols = [iv(g, tau) for tau in range(max(0, t - up.min_up + 1), t + 1)] + [iu(g, t)]
                rows.add(cols, [1.0] * (len(cols) - 1) + [-1.0], -np.inf, 0.0)
            if up.min_down > 1:
                cols = [iw(g, tau) for tau in range(max(0, t - up.min_down + 1), t + 1)] + [iu(g, t)]
                rows.add(cols, [1.0] * (len(cols) - 1) + [1.0], -np.inf, 1.0)
        # energy balance and reserve
        rows.add([iP(g, t) for g in range(G)] + [isn(j, t) for j in range(nl)], [1.0] * (G + nl), float((pd0 * demand_scale[t]).sum()), float((pd0 * demand_scale[t]).sum()))
        need = reserve_frac * float((pd0 * demand_scale[t]).sum())
        rows.add([iu(g, t) for g in range(G)] + [iP(g, t) for g in range(G)], [units[g].pmax for g in range(G)] + [-1.0] * G, need, np.inf)
    # carry-over of minimum up/down time from before the horizon
    for g, up in enumerate(units):
        if up.u0 and up.min_up > up.t_in_state:
            for t in range(min(T, up.min_up - up.t_in_state)):
                lb[iu(g, t)] = 1.0
        if (not up.u0) and up.min_down > up.t_in_state:
            for t in range(min(T, up.min_down - up.t_in_state)):
                ub[iu(g, t)] = 0.0
    if ramping:
        _ramp_rows(rows, T, units, iP, iu, iv, iw)
    if fixed_u is not None:
        for t in range(T):
            for g in range(G):
                lb[iu(g, t)] = ub[iu(g, t)] = float(fixed_u[t, g])
    n_static = rows.n
    cuts: list = []
    lodf = dc.lodf() if n1 else None
    if warm_lp and not relax_commitment and init_cuts is None:
        # network rows are the expensive part of the MILP loop: find them on the LP relaxation first (seconds), then hand them to the MILP so it rarely needs another round
        pre = commit(net, demand_scale, units, dt_h, voll, reserve_frac, n1, emergency, ramping, True, 1e-2, time_limit_s, max_cut_iter, None, dc, False)
        init_cuts = pre.info["cuts"]
    for (t_c, sgn_c, coeff_c, lim_c) in (init_cuts or []):
        pd_c = pd0 * demand_scale[t_c]
        cols_c = [iP(g, t_c) for g in range(G)] + [isn(j, t_c) for j in range(nl)]
        vals_c = [coeff_c[bus_g[g]] for g in range(G)] + [coeff_c[b] for b in load_buses]
        rows.add(cols_c, [sgn_c * v for v in vals_c], -np.inf, lim_c + sgn_c * float(coeff_c @ pd_c))
        cuts.append((t_c, sgn_c, coeff_c, lim_c))
    res, it = None, 0
    for it in range(1, max_cut_iter + 1):
        A = rows.matrix()
        res = milp(cost, constraints=LinearConstraint(A, np.array(rows.lo), np.array(rows.hi)), integrality=integrality, bounds=Bounds(lb, ub),
                   options={"mip_rel_gap": mip_gap, "time_limit": time_limit_s})
        if res.x is None:
            raise RuntimeError(f"unit commitment infeasible/failed: {res.message}")
        x = res.x
        P = x[:nP].reshape(T, G); shed = np.zeros((T, nb))
        for t in range(T):
            shed[t, load_buses] = x[base["s"] + t * nl: base["s"] + (t + 1) * nl]
        flow = np.array([dc.ptdf @ (np.bincount(bus_g, P[t], nb) + shed[t] - pd0 * demand_scale[t]) for t in range(T)])
        viol = [(t, vv) for t in range(T) for vv in _check_flows(dc, flow[t], n1, lodf, emergency)]
        if not viol:
            break
        for t, (l, k, sgn, coeff, lim) in viol[:400]:
            pd_t = pd0 * demand_scale[t]
            cols = [iP(g, t) for g in range(G)] + [isn(j, t) for j in range(nl)]
            vals = [coeff[bus_g[g]] for g in range(G)] + [coeff[b] for b in load_buses]
            # sgn * coeff . (E x - pd) <= lim
            rows.add(cols, [sgn * v for v in vals], -np.inf, lim + sgn * float(coeff @ pd_t))
            cuts.append((t, sgn, coeff, lim))
    u = np.rint(x[base["u"]:base["u"] + nU]).reshape(T, G)
    v = np.rint(x[base["v"]:base["v"] + nU]).reshape(T, G)
    out = UCResult(P, u, v, shed, float(res.fun), status=str(res.message), gap=float(getattr(res, "mip_gap", 0.0) or 0.0), rows_added=len(cuts), iterations=it,
                   demand=np.array([(pd0 * s).sum() for s in demand_scale]), flow=flow)
    out.info["cuts"] = cuts
    if price:
        _price(out, net, dc, units, demand_scale, dt_h, voll, reserve_frac, ramping, cuts, lodf, n1, emergency)
    return out


def _price(out: UCResult, net, dc, units, demand_scale, dt_h, voll, reserve_frac, ramping, cuts, lodf, n1, emergency) -> None:
    """Fix u; re-solve the multi-period dispatch as an LP with the network rows found so far; LMP[t, b] from the duals."""
    T, G = out.u.shape
    nb = dc.n
    pd0 = net.bus[:, PD]
    load_buses = np.where(pd0 > 0)[0]
    nl = len(load_buses)
    bus_g = dc.bus_of_gen
    ncol = T * G + T * nl
    iP = lambda g, t: t * G + g
    isn = lambda j, t: T * G + t * nl + j
    cvec, lbv, ubv = np.zeros(ncol), np.zeros(ncol), np.zeros(ncol)
    for t in range(T):
        pd_t = pd0 * demand_scale[t]
        for g, up in enumerate(units):
            cvec[iP(g, t)] = up.cost * dt_h
            lbv[iP(g, t)], ubv[iP(g, t)] = up.pmin * out.u[t, g], up.pmax * out.u[t, g]
        for j, b in enumerate(load_buses):
            cvec[isn(j, t)], ubv[isn(j, t)] = voll * dt_h, pd_t[b]

    def row(cols, vals):
        r = np.zeros(ncol)
        r[cols] = vals
        return r
    Aeq = np.array([row([iP(g, t) for g in range(G)] + [isn(j, t) for j in range(nl)], [1.0] * (G + nl)) for t in range(T)])
    beq = np.array([float((pd0 * demand_scale[t]).sum()) for t in range(T)])
    A_ub, b_ub, kind = [], [], []                                   # kind: ("ramp",) | ("res", t) | ("cut", t, vector d rhs / d pd)
    u_all = np.vstack([np.array([float(up.u0) for up in units]), out.u])
    if ramping:
        for g, up in enumerate(units):
            su, sd = max(up.pmin, up.ramp_up), max(up.pmin, up.ramp_down)
            for t in range(T):
                vt, wt = max(0.0, u_all[t + 1, g] - u_all[t, g]), max(0.0, u_all[t, g] - u_all[t + 1, g])
                if t == 0:
                    p_prev = up.p0 * up.u0
                    A_ub.append(row([iP(g, 0)], [1.0])); b_ub.append(p_prev + up.ramp_up * u_all[0, g] + su * vt)
                    A_ub.append(row([iP(g, 0)], [-1.0])); b_ub.append(-p_prev + up.ramp_down * u_all[1, g] + sd * wt)
                else:
                    A_ub.append(row([iP(g, t), iP(g, t - 1)], [1.0, -1.0])); b_ub.append(up.ramp_up * u_all[t, g] + su * vt)
                    A_ub.append(row([iP(g, t - 1), iP(g, t)], [1.0, -1.0])); b_ub.append(up.ramp_down * u_all[t + 1, g] + sd * wt)
                kind += [("ramp",), ("ramp",)]
    for t in range(T):
        need = reserve_frac * float(beq[t])
        A_ub.append(row([iP(g, t) for g in range(G)], [1.0] * G)); b_ub.append(sum(units[g].pmax * out.u[t, g] for g in range(G)) - need)
        kind.append(("res", t))
    for t, sgn, coeff, lim in cuts:
        pd_t = pd0 * demand_scale[t]
        cols = [iP(g, t) for g in range(G)] + [isn(j, t) for j in range(nl)]
        A_ub.append(row(cols, [sgn * coeff[bus_g[g]] for g in range(G)] + [sgn * coeff[b] for b in load_buses])); b_ub.append(lim + sgn * float(coeff @ pd_t))
        kind.append(("cut", t, sgn * coeff))
    res = linprog(cvec, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=Aeq, b_eq=beq, bounds=list(zip(lbv, ubv)), method="highs")
    if res.status != 0:
        out.info["lmp_status"] = f"pricing LP failed: {res.message}"
        return
    lam = res.eqlin.marginals / dt_h                                 # $/MW per period -> $/MWh
    mu = res.ineqlin.marginals / dt_h
    lmp = np.tile(lam[:, None], (1, nb))
    for k, mk in zip(kind, mu):
        if k[0] == "res":
            lmp[k[1]] += -reserve_frac * mk
        elif k[0] == "cut":
            lmp[k[1]] += k[2] * mk
    for t in range(T):
        for j, b in enumerate(load_buses):
            if res.x[isn(j, t)] > 1e-6:
                lmp[t, b] = voll
    out.lmp = lmp
    P = res.x[:T * G].reshape(T, G)
    out.p = P                                                       # re-dispatch at the fixed commitment (identical cost; consistent with the prices)
    cost_g, rev_g = np.zeros(G), np.zeros(G)
    for g, up in enumerate(units):
        rev_g[g] = float((lmp[:, bus_g[g]] * P[:, g]).sum()) * dt_h
        starts = np.maximum(0.0, np.diff(np.concatenate([[float(up.u0)], out.u[:, g]]))).sum()
        cost_g[g] = float((up.cost * P[:, g]).sum() * dt_h + up.noload_cost * out.u[:, g].sum() * dt_h + up.startup_cost * starts)
    upl = np.maximum(0.0, cost_g - rev_g)
    out.uplift = {"total": float(upl.sum()), "by_unit": upl.tolist(), "revenue": float(rev_g.sum()), "cost": float(cost_g.sum())}
    out.info["lmp_status"] = "ok"
    out.info["ramp_binding_rows"] = int(sum(1 for k, mk in zip(kind, mu) if k[0] == "ramp" and abs(mk) > 1e-9))


def ramp_violations(p: np.ndarray, units: list[UnitParams], tol: float = 1e-6) -> int:
    """Count of (unit, period) steps where output changes faster than the unit's ramp rate (start-ups/shut-downs excluded)."""
    n = 0
    for g, up in enumerate(units):
        for t in range(1, p.shape[0]):
            d = p[t, g] - p[t - 1, g]
            if p[t - 1, g] > 1e-6 and p[t, g] > 1e-6 and (d > up.ramp_up + tol or -d > up.ramp_down + tol):
                n += 1
    return n


def static_dispatch_series(net: Network, demand_scale: np.ndarray, units: list[UnitParams], dc: DCModel | None = None, voll: float = 1000.0) -> np.ndarray:
    """What the single-period market would do: re-clear each period independently with all units committed and no inter-period coupling."""
    from .market import clear
    dc = dc or DCModel(net)
    c = np.array([u.cost for u in units])
    return np.array([clear(net, c, demand_scale=float(s), model=dc, voll=voll).pg for s in demand_scale])


def commit_rolling(net: Network, demand_scale: np.ndarray, units: list[UnitParams], window: int = 16, advance: int = 8, **kw) -> UCResult:
    """Rolling-horizon UC for large cases: solve `window` periods, keep the first `advance`, restart from the state reached (status, output, time in state), repeat.
    Each window is a full `commit` (ramps, min up/down, reserve, network rows, optional N-1); the stitched schedule satisfies every constraint at the joints because the
    next window starts from the committed state. Cost is the sum of the kept parts (not a global optimum: the price of looking `window - advance` periods ahead only)."""
    import copy
    T = len(demand_scale)
    us = copy.deepcopy(units)
    P, U, V, S, FL, LM = [], [], [], [], [], []
    cost, t0, last = 0.0, 0, None
    dt_h = kw.get("dt_h", 0.25)
    while t0 < T:
        w = min(window, T - t0)
        keep = w if t0 + w >= T else min(advance, w)
        r = commit(net, np.asarray(demand_scale[t0:t0 + w]), us, **kw)
        P.append(r.p[:keep]); U.append(r.u[:keep]); V.append(r.v[:keep]); S.append(r.shed[:keep]); FL.append(r.flow[:keep])
        if r.lmp is not None:
            LM.append(r.lmp[:keep])
        cost += float(sum(((us[g].cost * r.p[t, g]) * dt_h + us[g].noload_cost * r.u[t, g] * dt_h + us[g].startup_cost * r.v[t, g]) for t in range(keep) for g in range(len(us))) + sum(kw.get("voll", 1000.0) * dt_h * r.shed[t].sum() for t in range(keep)))
        for g, up in enumerate(us):                                               # next window starts from the state at the end of the kept part
            u_end = int(r.u[keep - 1, g])
            run = 1
            while run < keep and int(r.u[keep - 1 - run, g]) == u_end:
                run += 1
            up.t_in_state = run + (up.t_in_state if (run == keep and u_end == up.u0) else 0)
            up.u0, up.p0 = u_end, float(r.p[keep - 1, g])
        t0 += keep
        last = r
    out = UCResult(np.vstack(P), np.vstack(U), np.vstack(V), np.vstack(S), cost, status="rolling", flow=np.vstack(FL), iterations=0,
                   demand=np.array([(net.bus[:, PD] * s).sum() for s in demand_scale]))
    if LM:
        out.lmp = np.vstack(LM)
    out.info["windows"] = -(-T // advance)
    return out
