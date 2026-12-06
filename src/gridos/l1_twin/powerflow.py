"""Layer 1 — bus-level power flow: AC Newton-Raphson (polar), DC, Q-limits, N-1, loadability.

Native numpy implementation, validated against pandapower on IEEE 14/30/118/300
(see tests/test_powerflow.py and tools/export_cases.py). Data layout is MATPOWER.
Dense Jacobian for small cases; networks >= 400 buses dispatch to powerflow_sparse.py (sparse CSR Ybus/Jacobian + SuperLU).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

# MATPOWER columns
B_I, B_TYPE, PD, QD, GS, BS, B_AREA, VM, VA, BASEKV, ZONE, VMAX, VMIN = range(13)
G_BUS, PG, QG, QMAX, QMIN, VG, MBASE, G_STATUS, PMAX, PMIN = range(10)
F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, RATE_B, RATE_C, TAP, SHIFT, BR_STATUS = range(11)
PQ, PV, REF = 1, 2, 3


class PowerFlowError(Exception):
    pass


@dataclass
class Network:
    name: str
    base_mva: float
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray

    @classmethod
    def from_json(cls, path_or_name: str) -> "Network":
        p = Path(path_or_name)
        if not p.exists():
            p = Path(str(resources.files("gridos.l1_twin") / "cases" / f"{path_or_name}.json"))
        d = json.loads(p.read_text())
        return cls(d["name"], d["baseMVA"], np.array(d["bus"], float), np.array(d["gen"], float),
                   np.array(d["branch"], float))

    def copy(self) -> "Network":
        return Network(self.name, self.base_mva, self.bus.copy(), self.gen.copy(), self.branch.copy())

    @property
    def n(self) -> int:
        return self.bus.shape[0]

    def scale_load(self, k: float) -> "Network":
        c = self.copy(); c.bus[:, PD] *= k; c.bus[:, QD] *= k
        return c

    def with_derived_ratings(self, margin: float = 1.25, floor_mva: float = 30.0) -> "Network":
        """The bundled IEEE cases carry placeholder ratings (9900 / 2e7 MVA). Derive realistic thermal limits
        as `margin` x base-case flow so loading/N-1/protection results are meaningful."""
        r = ac_power_flow(self)
        c = self.copy()
        smax = np.maximum(np.hypot(r.p_from, r.q_from), np.hypot(r.p_to, r.q_to))
        c.branch[:, RATE_A] = np.maximum(floor_mva, margin * smax)
        return c

    def subnetwork(self, bus_idx) -> "Network":
        bus_idx = np.asarray(sorted(bus_idx))
        ids = set(self.bus[bus_idx, B_I].astype(int))
        gm = np.array([int(g[G_BUS]) in ids for g in self.gen])
        bm = np.array([int(a) in ids and int(b) in ids for a, b in self.branch[:, [F_BUS, T_BUS]]])
        return Network(self.name + "-sub", self.base_mva, self.bus[bus_idx].copy(), self.gen[gm].copy(), self.branch[bm].copy())

    def with_branch_out(self, idx: int) -> "Network":
        c = self.copy(); c.branch[idx, BR_STATUS] = 0
        return c


@dataclass
class PFResult:
    converged: bool
    iterations: int
    v: np.ndarray                 # complex bus voltages (pu)
    vm: np.ndarray
    va_deg: np.ndarray
    p_from: np.ndarray            # MW
    q_from: np.ndarray
    p_to: np.ndarray
    q_to: np.ndarray
    loading_pct: np.ndarray       # max(|Sf|,|St|)/RATE_A (nan if unrated)
    loss_mw: float
    slack_p_mw: float
    gen_q_mvar: np.ndarray        # per generator row
    pv_to_pq: list = field(default_factory=list)

    @property
    def min_vm(self) -> float:
        return float(self.vm.min())


def _idx(net: Network):
    return {int(b): i for i, b in enumerate(net.bus[:, B_I])}


def build_ybus(net: Network):
    n, m = net.n, net.branch.shape[0]
    ix = _idx(net)
    Y = np.zeros((n, n), complex)
    Yf = np.zeros((m, n), complex); Yt = np.zeros((m, n), complex)
    f = np.array([ix[int(b)] for b in net.branch[:, F_BUS]]); t = np.array([ix[int(b)] for b in net.branch[:, T_BUS]])
    for k, br in enumerate(net.branch):
        if br[BR_STATUS] == 0:
            continue
        ys = 1.0 / (br[BR_R] + 1j * br[BR_X])
        bc = br[BR_B]
        tap = br[TAP] if br[TAP] != 0 else 1.0
        tt = tap * np.exp(1j * np.deg2rad(br[SHIFT]))
        Ytt = ys + 1j * bc / 2
        Yff = Ytt / (tt * np.conj(tt))
        Yft = -ys / np.conj(tt)
        Ytf = -ys / tt
        Y[f[k], f[k]] += Yff; Y[f[k], t[k]] += Yft; Y[t[k], f[k]] += Ytf; Y[t[k], t[k]] += Ytt
        Yf[k, f[k]], Yf[k, t[k]] = Yff, Yft
        Yt[k, f[k]], Yt[k, t[k]] = Ytf, Ytt
    Y += np.diag((net.bus[:, GS] + 1j * net.bus[:, BS]) / net.base_mva)
    return Y, Yf, Yt, f, t


def _dS_dV(Y, V):
    Ibus = Y @ V
    dV = np.diag(V); dI = np.diag(Ibus)
    Vn = V / np.abs(V)
    dS_dVa = 1j * dV @ np.conj(dI - Y @ dV)
    dS_dVm = dV @ np.conj(Y @ np.diag(Vn)) + np.conj(dI) @ np.diag(Vn)
    return dS_dVa, dS_dVm


def ac_power_flow(net: Network, tol: float = 1e-8, max_iter: int = 30, enforce_q_lims: bool = False,
                  v0: np.ndarray | None = None, method: str = "auto") -> PFResult:
    """method: "dense" | "sparse" | "auto" (sparse from 400 buses up; see powerflow_sparse.py)."""
    if method == "sparse" or (method == "auto" and net.n >= 400):
        from .powerflow_sparse import ac_power_flow_sparse
        return ac_power_flow_sparse(net, tol, max_iter, enforce_q_lims, v0)
    ix = _idx(net)
    n = net.n
    Y, Yf, Yt, f, t = build_ybus(net)
    btype = net.bus[:, B_TYPE].astype(int).copy()
    # bus types follow in-service generators
    gens_at = {i: [] for i in range(n)}
    for gi, g in enumerate(net.gen):
        if g[G_STATUS] > 0:
            gens_at[ix[int(g[G_BUS])]].append(gi)
    for i in range(n):
        if btype[i] in (PV, REF) and not gens_at[i]:
            btype[i] = PQ
    refs = np.where(btype == REF)[0]
    if len(refs) == 0:
        raise PowerFlowError("no slack bus")
    Vm = np.where(np.isin(btype, (PV, REF)), 1.0, 1.0)
    for i in range(n):
        if gens_at[i]:
            Vm[i] = net.gen[gens_at[i][0], VG]
    V = Vm * np.exp(1j * np.zeros(n)) if v0 is None else v0.copy()
    if v0 is not None:
        for i in range(n):
            if btype[i] in (PV, REF) and gens_at[i]:
                V[i] = net.gen[gens_at[i][0], VG] * V[i] / abs(V[i])
    Sbase = -(net.bus[:, PD] + 1j * net.bus[:, QD]) / net.base_mva
    for i in range(n):
        for gi in gens_at[i]:
            Sbase[i] += net.gen[gi, PG] / net.base_mva
    q_override: dict[int, float] = {}
    converted: list = []
    total_iter = 0
    for _outer in range(12):
        pv = np.where(btype == PV)[0]; pq = np.where(btype == PQ)[0]
        pvpq = np.concatenate([pv, pq])
        Sspec = Sbase.copy()
        for i, q in q_override.items():
            Sspec[i] = Sspec[i].real + 1j * ((q - net.bus[i, QD]) / net.base_mva)
        ok = False
        for it in range(max_iter + 1):
            S = V * np.conj(Y @ V)
            mis = S - Sspec
            F = np.concatenate([mis[pvpq].real, mis[pq].imag])
            if np.max(np.abs(F)) < tol:
                ok = True; break
            if it == max_iter:
                break
            dVa, dVm = _dS_dV(Y, V)
            J = np.block([[dVa[np.ix_(pvpq, pvpq)].real, dVm[np.ix_(pvpq, pq)].real],
                          [dVa[np.ix_(pq, pvpq)].imag, dVm[np.ix_(pq, pq)].imag]])
            try:
                dx = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError as e:
                raise PowerFlowError("singular Jacobian") from e
            Va, Vm_ = np.angle(V), np.abs(V)
            Va[pvpq] += dx[:len(pvpq)]
            Vm_[pq] += dx[len(pvpq):]
            V = Vm_ * np.exp(1j * Va)
            total_iter += 1
        if not ok:
            raise PowerFlowError(f"NR did not converge ({max_iter} iterations)")
        if not enforce_q_lims:
            break
        # Q-limit check on PV buses
        S = V * np.conj(Y @ V)
        qgen_bus = S.imag * net.base_mva + net.bus[:, QD]
        changed = False
        for i in pv:
            qmax = sum(net.gen[gi, QMAX] for gi in gens_at[i]); qmin = sum(net.gen[gi, QMIN] for gi in gens_at[i])
            if qgen_bus[i] > qmax + 1e-6 or qgen_bus[i] < qmin - 1e-6:
                btype[i] = PQ; q_override[i] = min(max(qgen_bus[i], qmin), qmax); converted.append(int(net.bus[i, B_I])); changed = True
        if not changed:
            break
    Sf = V[f] * np.conj(Yf @ V) * net.base_mva
    St = V[t] * np.conj(Yt @ V) * net.base_mva
    out = net.branch[:, BR_STATUS] == 0
    Sf[out] = 0; St[out] = 0
    rate = net.branch[:, RATE_A]
    smax = np.maximum(np.abs(Sf), np.abs(St))
    loading = np.where(rate > 0, smax / np.where(rate > 0, rate, 1) * 100, np.nan)
    Sinj = V * np.conj(Y @ V) * net.base_mva
    slack_p = float(Sinj[refs[0]].real + net.bus[refs[0], PD])
    gq = np.zeros(net.gen.shape[0])
    qbus = Sinj.imag + net.bus[:, QD]
    for i in range(n):
        if gens_at[i]:
            share = len(gens_at[i])
            for gi in gens_at[i]:
                gq[gi] = qbus[i] / share
    return PFResult(True, total_iter, V, np.abs(V), np.rad2deg(np.angle(V)), Sf.real, Sf.imag, St.real, St.imag,
                    loading, float((Sf.real + St.real).sum()), slack_p, gq, converted)


def ac_power_flow_vdep(net: Network, ep: float = 1.0, eq: float = 2.0, tol: float = 1e-7, max_outer: int = 25, **kw) -> PFResult:
    """AC power flow with voltage-dependent loads: P = P0*|V|^ep, Q = Q0*|V|^eq (ep=1, eq=2 ~ typical mixed load)."""
    work, vm, v0 = net.copy(), np.ones(net.n), None
    for _ in range(max_outer):
        work.bus[:, PD] = net.bus[:, PD] * vm ** ep
        work.bus[:, QD] = net.bus[:, QD] * vm ** eq
        r = ac_power_flow(work, v0=v0, **kw)
        if np.max(np.abs(r.vm - vm)) < tol:
            return r
        vm, v0 = r.vm, r.v
    raise PowerFlowError("voltage-dependent load iteration did not converge")


def dc_power_flow(net: Network):
    """Linear B-theta approximation; returns (theta_rad, branch_flow_MW)."""
    ix = _idx(net); n = net.n
    f = np.array([ix[int(b)] for b in net.branch[:, F_BUS]]); t = np.array([ix[int(b)] for b in net.branch[:, T_BUS]])
    live = net.branch[:, BR_STATUS] > 0
    tap = np.where(net.branch[:, TAP] == 0, 1.0, net.branch[:, TAP])
    b = np.where(live, 1.0 / (net.branch[:, BR_X] * tap), 0.0)
    B = np.zeros((n, n))
    np.add.at(B, (f, f), b); np.add.at(B, (t, t), b); np.add.at(B, (f, t), -b); np.add.at(B, (t, f), -b)
    P = -net.bus[:, PD].copy()
    for g in net.gen:
        if g[G_STATUS] > 0:
            P[ix[int(g[G_BUS])]] += g[PG]
    P = P / net.base_mva
    shift = np.deg2rad(net.branch[:, SHIFT]) * live
    Pshift = np.zeros(n)
    np.add.at(Pshift, f, -b * shift); np.add.at(Pshift, t, b * shift)
    ref = int(np.where(net.bus[:, B_TYPE] == REF)[0][0])
    idx = [i for i in range(n) if i != ref]
    theta = np.zeros(n)
    theta[idx] = np.linalg.solve(B[np.ix_(idx, idx)], (P - Pshift)[idx])
    flow = b * (theta[f] - theta[t] - shift) * net.base_mva
    return theta, flow


def islands(net: Network) -> int:
    ix = _idx(net)
    live = net.branch[:, BR_STATUS] > 0
    f = [ix[int(b)] for b in net.branch[live, F_BUS]]; t = [ix[int(b)] for b in net.branch[live, T_BUS]]
    A = coo_matrix((np.ones(len(f)), (f, t)), shape=(net.n, net.n))
    return connected_components(A, directed=False)[0]


def n_minus_1(net: Network, base: PFResult | None = None, overload_pct: float = 100.0) -> list[dict]:
    """Screen every single-branch outage with a warm-started AC solve."""
    base = base or ac_power_flow(net)
    vmax, vmin = net.bus[:, VMAX], net.bus[:, VMIN]
    rows = []
    for k in range(net.branch.shape[0]):
        if net.branch[k, BR_STATUS] == 0:
            continue
        c = net.with_branch_out(k)
        row = {"branch": k, "from": int(net.branch[k, F_BUS]), "to": int(net.branch[k, T_BUS])}
        if islands(c) > 1:
            row.update(status="islanding", overloads=[], voltage_violations=[]); rows.append(row); continue
        try:
            r = ac_power_flow(c, v0=base.v)
        except PowerFlowError:
            row.update(status="diverged", overloads=[], voltage_violations=[]); rows.append(row); continue
        over = [int(i) for i in np.where(np.nan_to_num(r.loading_pct) > overload_pct)[0]]
        volt = [int(net.bus[i, B_I]) for i in np.where((r.vm > vmax + 1e-9) | (r.vm < vmin - 1e-9))[0]]
        row.update(status="secure" if not over and not volt else "violation", overloads=over,
                   voltage_violations=volt, max_loading=float(np.nanmax(r.loading_pct)) if np.isfinite(r.loading_pct).any() else None,
                   min_vm=r.min_vm)
        rows.append(row)
    return rows


def loadability_margin(net: Network, step: float = 0.05, k_max: float = 3.0) -> dict:
    """Uniform load multipliers: `collapse_k` = last converged solution, `secure_k` = last one that also
    respects bus voltage limits and branch ratings (the operationally meaningful margin)."""
    k, v0, collapse, secure = 1.0, None, None, None
    vmax, vmin = net.bus[:, VMAX], net.bus[:, VMIN]
    while k <= k_max:
        try:
            r = ac_power_flow(net.scale_load(k), v0=v0)
        except PowerFlowError:
            break
        collapse, v0 = k, r.v
        ok_v = bool(np.all((r.vm <= vmax + 1e-9) & (r.vm >= vmin - 1e-9)))
        ok_i = bool(np.all(np.nan_to_num(r.loading_pct) <= 100.0))
        if ok_v and ok_i:
            secure = k
        k = round(k + step, 6)
    return {"secure_k": secure, "collapse_k": collapse}


def summarize(net: Network, r: PFResult) -> dict:
    return {"case": net.name, "buses": net.n, "branches": int(net.branch.shape[0]), "iterations": r.iterations,
            "min_vm": round(r.min_vm, 4), "max_vm": round(float(r.vm.max()), 4),
            "loss_mw": round(r.loss_mw, 3), "slack_p_mw": round(r.slack_p_mw, 2),
            "max_loading_pct": None if not np.isfinite(r.loading_pct).any() else round(float(np.nanmax(r.loading_pct)), 1)}


def partition_zones(net: Network, k: int = 2) -> list[list[int]]:
    """Split the network into k generation-bearing zones: seeds = slack bus + farthest generator buses
    (electrical distance, series reactance), every bus joins its nearest seed. Each zone is guaranteed
    to contain at least one in-service generator, so it can run as a frequency area."""
    from scipy.sparse.csgraph import shortest_path
    ix = _idx(net); n = net.n
    W = np.zeros((n, n))
    for br in net.branch:
        if br[BR_STATUS] > 0:
            i, j = ix[int(br[F_BUS])], ix[int(br[T_BUS])]
            w = abs(br[BR_X]) or 1e-4
            W[i, j] = W[j, i] = w if W[i, j] == 0 else min(W[i, j], w)
    D = shortest_path(W, directed=False)
    gen_buses = sorted({ix[int(g[G_BUS])] for g in net.gen if g[G_STATUS] > 0})
    slack = int(np.where(net.bus[:, B_TYPE] == REF)[0][0])
    seeds = [slack]
    while len(seeds) < k:
        cand = [b for b in gen_buses if b not in seeds]
        seeds.append(max(cand, key=lambda b: min(D[b, s] for s in seeds)))
    lab = np.argmin(np.stack([D[:, s] for s in seeds], axis=1), axis=1)
    return [list(np.where(lab == z)[0]) for z in range(k)]
