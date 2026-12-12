"""Layer 1 — sparse Newton-Raphson AC power flow (CSR Ybus/Jacobian).

Same data layout, same PFResult and the same numerics as the dense solver in powerflow.py (cross-checked on IEEE 14/30/118/300 to
1e-9 pu and against pandapower on the PEGASE 1354/2869/9241 cases). `ac_power_flow(net)` dispatches here automatically for
networks with >= SPARSE_THRESHOLD buses.

With ``gridos_native`` built, the whole Newton inner loop (mismatch, sparse J11/J12/J21/J22 assembly straight into CSR, RCM+LU step, voltage
update) runs in Rust (``native_bridge.nr_solve``); the outer PV->PQ reactive-limit loop stays here. Without the extension the loop below runs
in Python/scipy with the same convergence test and iteration count (``NR_BACKEND`` records which one ran last).
The optional PyO3 kernel also attempts a Jacobi-preconditioned CSR BiCGSTAB Newton step; a residual-checked result is accepted, otherwise SuperLU solves
the step. ACOPF verification reuses this path through ``ac_power_flow`` on large cases. No n x n dense matrices are formed here.
Not implemented here: continuation/PV-curve tracing, distributed slack, three-winding transformers (not in the MATPOWER layout).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags
from scipy.sparse.linalg import splu

from gridos.native import extension as _native
from .powerflow import (B_I, B_TYPE, BR_B, BR_R, BR_STATUS, BR_X, BS, F_BUS, G_BUS, G_STATUS, GS, PD, PG, PQ, PV, QD, QMAX, QMIN,
                        RATE_A, REF, SHIFT, T_BUS, TAP, VG, Network, PFResult, PowerFlowError)

SPARSE_THRESHOLD = 400
LU_THRESHOLD = 2000        # unknowns above which the direct Rust LU replaces BiCGSTAB
NATIVE_SOLVE_FALLBACKS = 0
NR_BACKEND = "python"          # backend of the most recent inner Newton loop: "rust" or "python"


def _solve_sparse_step(jacobian, mismatch: np.ndarray) -> np.ndarray:
    """Try the optional CSR BiCGSTAB kernel, retaining SuperLU as the robust fallback."""
    global NATIVE_SOLVE_FALLBACKS
    if jacobian.shape[0] >= LU_THRESHOLD:
        # large systems: Rust RCM+LU (direct, no iteration-count risk); falls back to SuperLU inside solve_sparse
        from ..native_bridge import solve_sparse
        try:
            return solve_sparse(jacobian, -mismatch)
        except (RuntimeError, ValueError) as exc:
            raise PowerFlowError("singular Jacobian") from exc
    if _native is not None:
        matrix = jacobian.tocsr()
        try:
            dx = _native.solve_csr_bicgstab(
                np.asarray(matrix.data, dtype=np.float64),
                np.asarray(matrix.indices, dtype=np.int64),
                np.asarray(matrix.indptr, dtype=np.int64),
                np.asarray(-mismatch, dtype=np.float64),
                min(1e-12, max(1e-14, float(np.max(np.abs(mismatch))) * 1e-6)),
                max(200, min(matrix.shape[0] * 4, 20_000)),
            )
            result = np.asarray(dx, dtype=float)
            scale = max(float(np.max(np.abs(mismatch))), 1.0)
            residual = np.max(np.abs(jacobian @ result + mismatch)) if result.shape == mismatch.shape else np.inf
            if result.shape == mismatch.shape and np.all(np.isfinite(result)) and residual <= 1e-10 * scale:
                return result
            NATIVE_SOLVE_FALLBACKS += 1
        except (RuntimeError, ValueError):
            NATIVE_SOLVE_FALLBACKS += 1
    try:
        return splu(jacobian.tocsc()).solve(-mismatch)
    except RuntimeError as exc:
        raise PowerFlowError("singular Jacobian") from exc


def build_ybus_sparse(net: Network):
    n, m = net.n, net.branch.shape[0]
    ix = {int(b): i for i, b in enumerate(net.bus[:, B_I])}
    f = np.array([ix[int(b)] for b in net.branch[:, F_BUS]]); t = np.array([ix[int(b)] for b in net.branch[:, T_BUS]])
    br = net.branch
    stat = (br[:, BR_STATUS] > 0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ys = np.where(stat > 0, 1.0 / (br[:, BR_R] + 1j * br[:, BR_X]), 0.0)
    bc = stat * br[:, BR_B]
    tap = np.where(br[:, TAP] == 0, 1.0, br[:, TAP]) * np.exp(1j * np.deg2rad(br[:, SHIFT]))
    ytt = ys + 1j * bc / 2
    yff = ytt / (tap * np.conj(tap))
    yft = -ys / np.conj(tap)
    ytf = -ys / tap
    rows = np.arange(m)
    Yf = csr_matrix((np.concatenate([yff, yft]), (np.concatenate([rows, rows]), np.concatenate([f, t]))), shape=(m, n))
    Yt = csr_matrix((np.concatenate([ytf, ytt]), (np.concatenate([rows, rows]), np.concatenate([f, t]))), shape=(m, n))
    Cf = csr_matrix((np.ones(m), (rows, f)), shape=(m, n)); Ct = csr_matrix((np.ones(m), (rows, t)), shape=(m, n))
    ysh = (net.bus[:, GS] + 1j * net.bus[:, BS]) / net.base_mva
    Y = (Cf.T @ Yf + Ct.T @ Yt + diags(ysh)).tocsr()
    return Y, Yf, Yt, f, t


def _dS_dV_sparse(Y, V):
    Ibus = Y @ V
    dV = diags(V); dI = diags(Ibus); Vn = diags(V / np.abs(V))
    dS_dVm = dV @ (Y @ Vn).conj() + dI.conj() @ Vn
    dS_dVa = 1j * dV @ (dI - Y @ dV).conj()
    return dS_dVa.tocsr(), dS_dVm.tocsr()


def ac_power_flow_sparse(net: Network, tol: float = 1e-8, max_iter: int = 30, enforce_q_lims: bool = False,
                         v0: np.ndarray | None = None) -> PFResult:
    global NR_BACKEND
    from .. import native_bridge as _nb
    n = net.n
    ix = {int(b): i for i, b in enumerate(net.bus[:, B_I])}
    Y, Yf, Yt, f, t = build_ybus_sparse(net)
    btype = net.bus[:, B_TYPE].astype(int).copy()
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
    Vm = np.ones(n)
    for i in range(n):
        if gens_at[i]:
            Vm[i] = net.gen[gens_at[i][0], VG]
    V = Vm.astype(complex) if v0 is None else v0.copy()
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
        try:
            native = _nb.nr_solve(Y, Sspec, V, pv, pq, tol, max_iter)
        except RuntimeError as exc:
            raise PowerFlowError(str(exc)) from exc
        if native is not None:
            NR_BACKEND = "rust"
            V, used, ok, _ = native
            total_iter += used
            if not ok:
                raise PowerFlowError(f"NR did not converge ({max_iter} iterations)")
        else:
            NR_BACKEND = "python"
        for it in range(0 if native is not None else max_iter + 1):
            mis = V * np.conj(Y @ V) - Sspec
            F = np.concatenate([mis[pvpq].real, mis[pq].imag])
            if np.max(np.abs(F)) < tol:
                ok = True; break
            if it == max_iter:
                break
            dVa, dVm = _dS_dV_sparse(Y, V)
            J11 = dVa[pvpq][:, pvpq].real; J12 = dVm[pvpq][:, pq].real
            J21 = dVa[pq][:, pvpq].imag; J22 = dVm[pq][:, pq].imag
            J = bmat([[J11, J12], [J21, J22]], format="csc")
            dx = _solve_sparse_step(J, F)
            if not np.all(np.isfinite(dx)):
                raise PowerFlowError("NR diverged (non-finite step)")
            Va, Vm_ = np.angle(V), np.abs(V)
            Va[pvpq] += dx[:len(pvpq)]
            Vm_[pq] += dx[len(pvpq):]
            V = Vm_ * np.exp(1j * Va)
            total_iter += 1
        if not ok:
            raise PowerFlowError(f"NR did not converge ({max_iter} iterations)")
        if not enforce_q_lims:
            break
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
            for gi in gens_at[i]:
                gq[gi] = qbus[i] / len(gens_at[i])
    return PFResult(True, total_iter, V, np.abs(V), np.rad2deg(np.angle(V)), Sf.real, Sf.imag, St.real, St.imag,
                    loading, float((Sf.real + St.real).sum()), slack_p, gq, converted)
