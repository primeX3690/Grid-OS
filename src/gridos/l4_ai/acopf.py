"""AC optimal power flow (polar form, SLSQP) — the Operational-Loop dispatcher of the V4 architecture (layer 4, 100 ms–2 s class for feeder/cell sized
problems, minutes for a national model: see docs/V4_ARCHITECTURE.md for measured times).

    min  sum_g c2_g Pg^2 + c1_g Pg + c0_g
    s.t. S_bus(V) - Sg + Sd = 0              (AC power balance, every bus)
         Vmin <= |V| <= Vmax,  Va_ref fixed
         Pmin <= Pg <= Pmax,  Qmin <= Qg <= Qmax
         |S_f|, |S_t| <= RATE_A              (branches with 0 < RATE_A < 9000; MATPOWER's 0 / 9900 mean "unlimited")

The answer is not trusted on the optimiser's word: `verify()` re-solves the dispatch with the independent Newton-Raphson power flow (`l1_twin.powerflow`) and
reports the residual mismatch and limit violations. Cross-validated against pandapower's OPF on the same case in `tests/test_v4_l4.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from gridos.l1_twin.powerflow import BR_STATUS, G_BUS, G_STATUS, PD, PG, PMAX, PMIN, QD, QMAX, QMIN, VMAX, VMIN, Network, ac_power_flow, build_ybus, _idx

QUAD_COST_IEEE14 = [(0.0430292599, 20.0, 0.0), (0.25, 20.0, 0.0), (0.01, 40.0, 0.0), (0.01, 40.0, 0.0), (0.01, 40.0, 0.0)]  # MATPOWER case14 gencost
RATE_UNLIMITED = 9000.0


@dataclass
class OpfResult:
    converged: bool
    cost: float
    pg_mw: np.ndarray
    qg_mvar: np.ndarray
    vm: np.ndarray
    va_deg: np.ndarray
    iterations: int
    message: str
    binding_branches: list[int] = field(default_factory=list)
    solve_s: float = 0.0


def _gens(net: Network):
    return [k for k, g in enumerate(net.gen) if g[G_STATUS] > 0]


def solve_acopf(net: Network, costs: list[tuple[float, float, float]] | None = None, *, max_iter: int = 400, ftol: float = 1e-10) -> OpfResult:
    import time
    t0 = time.perf_counter()
    ix = _idx(net)
    n, base = net.n, net.base_mva
    gk = _gens(net)
    ng = len(gk)
    if ng == 0:
        raise ValueError("no in-service generator")
    costs = costs if costs is not None else [(0.0, 10.0, 0.0)] * len(net.gen)
    c = np.array([costs[k] for k in gk], float)                     # c2, c1, c0 in $/h per MW^2 / MW / 1
    gbus = np.array([ix[int(net.gen[k, G_BUS])] for k in gk])
    Y, Yf, Yt, f, t = build_ybus(net)
    ref = int(np.where(net.bus[:, 1] == 3)[0][0])
    pd = (net.bus[:, PD] + 1j * net.bus[:, QD]) / base
    vmin, vmax = net.bus[:, VMIN], net.bus[:, VMAX]
    pmin, pmax = net.gen[gk, PMIN] / base, net.gen[gk, PMAX] / base
    qmin, qmax = net.gen[gk, QMIN] / base, net.gen[gk, QMAX] / base
    pmax = np.minimum(pmax, 1e3)                                    # "1e9 = unbounded" in some cases: keep the optimiser well scaled
    pmin = np.maximum(pmin, -1e3)
    rate = net.branch[:, 5] / base
    lim = np.where((net.branch[:, 5] > 0) & (net.branch[:, 5] < RATE_UNLIMITED) & (net.branch[:, BR_STATUS] > 0))[0]
    Cg = np.zeros((n, ng))
    Cg[gbus, np.arange(ng)] = 1.0

    def split(x):
        return x[:n], x[n:2 * n], x[2 * n:2 * n + ng], x[2 * n + ng:]

    def cost_fn(x):
        pg = split(x)[2] * base
        return float(np.sum(c[:, 0] * pg ** 2 + c[:, 1] * pg + c[:, 2])) / 1000.0         # k$/h keeps the objective O(1..10)

    def cost_grad(x):
        g = np.zeros_like(x)
        pg = x[2 * n:2 * n + ng] * base
        g[2 * n:2 * n + ng] = (2 * c[:, 0] * pg + c[:, 1]) * base / 1000.0
        return g

    def balance(x):
        va, vm, pg, qg = split(x)
        V = vm * np.exp(1j * va)
        mis = V * np.conj(Y @ V) - Cg @ (pg + 1j * qg) + pd
        return np.concatenate([mis.real, mis.imag])

    def flows(x):
        va, vm, _, _ = split(x)
        V = vm * np.exp(1j * va)
        return V[f[lim]] * np.conj(Yf[lim] @ V), V[t[lim]] * np.conj(Yt[lim] @ V)

    cons = [{"type": "eq", "fun": balance}]
    if len(lim):
        cons.append({"type": "ineq", "fun": lambda x: np.concatenate([rate[lim] ** 2 - np.abs(flows(x)[0]) ** 2, rate[lim] ** 2 - np.abs(flows(x)[1]) ** 2])})
    lo = np.concatenate([np.full(n, -np.pi), vmin, pmin, qmin]); hi = np.concatenate([np.full(n, np.pi), vmax, pmax, qmax])
    lo[ref] = hi[ref] = np.deg2rad(net.bus[ref, 8])
    x0 = np.concatenate([np.deg2rad(net.bus[:, 8]), np.clip(net.bus[:, 7], vmin, vmax), np.clip(net.gen[gk, PG] / base, pmin, pmax), np.clip(0 * qmin, qmin, qmax)])
    r = minimize(cost_fn, x0, jac=cost_grad, constraints=cons, bounds=list(zip(lo, hi)), method="SLSQP", options={"maxiter": max_iter, "ftol": ftol})
    va, vm, pg, qg = split(r.x)
    binding = []
    if len(lim):
        sf, st = flows(r.x)
        use = np.maximum(np.abs(sf), np.abs(st)) / rate[lim]
        binding = [int(lim[i]) for i in np.where(use > 0.999)[0]]
    ok = bool(r.success) and float(np.max(np.abs(balance(r.x)))) < 1e-5
    return OpfResult(ok, cost_fn(r.x) * 1000.0, pg * base, qg * base, vm, np.rad2deg(va), int(r.nit), str(r.message), binding, time.perf_counter() - t0)


def apply_dispatch(net: Network, res: OpfResult) -> Network:
    """Copy of `net` with the OPF dispatch written into the generators (PG and the voltage set-points of generator buses)."""
    import copy
    out = copy.deepcopy(net)
    ix = _idx(net)
    for j, k in enumerate(_gens(net)):
        out.gen[k, PG] = res.pg_mw[j]
        out.gen[k, 5] = res.vm[ix[int(net.gen[k, G_BUS])]]
    return out


@dataclass
class Verification:
    converged: bool
    max_mismatch_mw: float
    min_vm: float
    max_vm: float
    max_branch_loading: float
    violations: list[str]


def verify(net: Network, res: OpfResult, tol_mw: float = 0.05) -> Verification:
    """Independent check: run the Newton-Raphson power flow at the OPF dispatch and compare slack output and limits."""
    out = apply_dispatch(net, res)
    pf = ac_power_flow(out)
    ix = _idx(net)
    gk = _gens(net)
    sbus_p = pf.v * np.conj(build_ybus(out)[0] @ pf.v) * net.base_mva
    ref = int(np.where(net.bus[:, 1] == 3)[0][0])
    gen_at_ref = sum(res.pg_mw[gk.index(k)] for k in gk if ix[int(net.gen[k, G_BUS])] == ref)
    mism = abs(float(sbus_p[ref].real + net.bus[ref, PD]) - gen_at_ref)
    vm = np.abs(pf.v)
    viol = []
    if vm.min() < net.bus[:, VMIN].min() - 1e-4 or np.any(vm < net.bus[:, VMIN] - 1e-4) or np.any(vm > net.bus[:, VMAX] + 1e-4):
        viol.append("voltage limit")
    ld = 0.0
    lim = (net.branch[:, 5] > 0) & (net.branch[:, 5] < RATE_UNLIMITED)
    if lim.any():
        s = np.maximum(np.hypot(pf.p_from, pf.q_from), np.hypot(pf.p_to, pf.q_to))
        ld = float(np.max(s[lim] / net.branch[lim, 5]))
        if ld > 1.001:
            viol.append("branch limit")
    if mism > tol_mw:
        viol.append(f"slack mismatch {mism:.3f} MW")
    return Verification(True, mism, float(vm.min()), float(vm.max()), ld, viol)
