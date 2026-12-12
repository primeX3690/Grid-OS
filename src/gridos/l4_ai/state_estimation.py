"""Weighted-least-squares state estimation with bad-data processing — Operational Loop, layer 4 (V4 architecture).

State x = [theta (all buses but the reference), |V| (all buses)].  Measurements: bus P/Q injections, branch P/Q flows (both ends), voltage magnitudes and PMU
angles, each with its standard deviation.  Gauss–Newton on the weighted normal equations with analytic Jacobians (same polar formulation as `l1_twin.powerflow`).

Bad data: chi-square test on J(x̂) (alpha = 0.01) and largest-normalised-residual identification (|r_N| > 3), removing one measurement at a time and re-estimating.
Observability is checked from the rank of the Jacobian; an unobservable measurement set raises instead of returning a number.

Backends: with ``gridos_native`` built (``backend="auto"``), the Gauss-Newton loop — sparse H assembly, gain matrix G = HᵀWH, sparse LU step —
runs in Rust (``native_bridge.wls_estimate``) and the largest-normalised-residual step uses the sparse H from Rust with a sparse LU of G
(column blocks, no dense n x n). Without it, the original dense NumPy path below runs unchanged. Both give the same estimate (Gauss-Newton on
the normal equations vs. weighted least squares via lstsq: identical fixed point; cross-checked to < 1e-9 pu on IEEE 14/118).
An unobservable set is refused by both: matrix rank in Python, a (numerically) singular gain matrix in Rust.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from gridos import native_bridge as nb
from gridos.l1_twin.powerflow import Network, build_ybus
from gridos.l1_twin.powerflow_sparse import build_ybus_sparse

KINDS = ("vm", "va", "p", "q", "pf", "qf", "pt", "qt")


@dataclass(frozen=True)
class Meas:
    kind: str            # vm | va (PMU, rad) | p/q (bus injection, pu) | pf/qf (from-end flow, pu) | pt/qt (to-end flow, pu)
    idx: int             # bus index (vm, va, p, q) or branch index (pf, qf, pt, qt) — positional, 0-based
    value: float
    sigma: float


class Unobservable(RuntimeError):
    pass


@dataclass
class SEResult:
    v: np.ndarray
    converged: bool
    iterations: int
    j_value: float
    dof: int
    chi2_threshold: float
    bad_data_suspected: bool
    removed: list[Meas] = field(default_factory=list)
    residuals: np.ndarray | None = None
    solve_s: float = 0.0

    @property
    def vm(self) -> np.ndarray:
        return np.abs(self.v)

    @property
    def va_deg(self) -> np.ndarray:
        return np.rad2deg(np.angle(self.v))


class Estimator:
    def __init__(self, net: Network, backend: str = "auto"):
        if backend not in ("auto", "rust", "python"):
            raise ValueError("backend must be auto, rust or python")
        self.net = net
        self.n = net.n
        self.Ys, self.Yfs, self.Yts, f, t = build_ybus_sparse(net)          # sparse model: always built, O(nnz)
        self.f, self.t = np.asarray(f, dtype=int), np.asarray(t, dtype=int)
        self.m = net.branch.shape[0]
        self.ref = int(np.where(net.bus[:, 1] == 3)[0][0])
        self.nonref = np.array([i for i in range(self.n) if i != self.ref])
        if backend == "rust" and not nb.has("wls_estimate"):
            raise RuntimeError("backend='rust' requested but gridos_native (rust_core) is not built")
        self._backend = backend

    @property
    def backend(self) -> str:
        """'rust' when the native WLS kernel will run, else 'python' (decided per call, so GRIDOS_DISABLE_NATIVE is honoured)."""
        return "python" if self._backend == "python" or not nb.has("wls_estimate") else "rust"

    # dense matrices are only built for the pure-Python path (they are n x n / m x n)
    @functools.cached_property
    def _dense(self):
        Y, Yf, Yt, _, _ = build_ybus(self.net)
        Cf = np.zeros((self.m, self.n)); Ct = np.zeros((self.m, self.n))
        Cf[np.arange(self.m), self.f] = 1.0; Ct[np.arange(self.m), self.t] = 1.0
        return Y, Yf, Yt, Cf, Ct

    Y = property(lambda self: self._dense[0])
    Yf = property(lambda self: self._dense[1])
    Yt = property(lambda self: self._dense[2])
    Cf = property(lambda self: self._dense[3])
    Ct = property(lambda self: self._dense[4])

    @staticmethod
    def _codes(meas: list[Meas]):
        try:
            return np.array([KINDS.index(q.kind) for q in meas], dtype=np.int64), np.array([q.idx for q in meas], dtype=np.int64)
        except ValueError as e:
            raise ValueError(f"unknown measurement kind (expected one of {KINDS})") from e

    # --- model -------------------------------------------------------------------------------------------------------------------
    def _terms(self, V):
        Sb = V * np.conj(self.Ys @ V)
        If, It = self.Yfs @ V, self.Yts @ V
        return Sb, V[self.f] * np.conj(If), V[self.t] * np.conj(It), If, It

    def h(self, meas: list[Meas], V) -> np.ndarray:
        if not meas:
            return np.empty(0)
        Sb, Sf, St, _, _ = self._terms(V)
        code, idx = self._codes(meas)
        table = np.zeros((8, len(meas)))
        for c, src in enumerate((np.abs(V), np.angle(V), Sb.real, Sb.imag, Sf.real, Sf.imag, St.real, St.imag)):
            sel = code == c
            if sel.any():
                table[c, sel] = src[idx[sel]]
        return table[code, np.arange(len(meas))]

    def jac(self, meas: list[Meas], V) -> np.ndarray:
        n, m = self.n, self.m
        Vn = V / np.abs(V)
        dV, dVn = np.diag(V), np.diag(Vn)
        Ib = self.Y @ V
        dSb_a = 1j * dV @ np.conj(np.diag(Ib) - self.Y @ dV)
        dSb_m = dV @ np.conj(self.Y @ dVn) + np.conj(np.diag(Ib)) @ dVn
        If, It = self.Yf @ V, self.Yt @ V
        dSf_a = 1j * (np.conj(np.diag(If)) @ self.Cf @ dV - np.diag(self.Cf @ V) @ np.conj(self.Yf @ dV))
        dSf_m = np.diag(self.Cf @ V) @ np.conj(self.Yf @ dVn) + np.conj(np.diag(If)) @ self.Cf @ dVn
        dSt_a = 1j * (np.conj(np.diag(It)) @ self.Ct @ dV - np.diag(self.Ct @ V) @ np.conj(self.Yt @ dV))
        dSt_m = np.diag(self.Ct @ V) @ np.conj(self.Yt @ dVn) + np.conj(np.diag(It)) @ self.Ct @ dVn
        H = np.zeros((len(meas), 2 * n))
        for k, z in enumerate(meas):
            if z.kind == "vm":
                H[k, n + z.idx] = 1.0
            elif z.kind == "va":
                H[k, z.idx] = 1.0
            else:
                row = {"p": lambda: (dSb_a[z.idx].real, dSb_m[z.idx].real), "q": lambda: (dSb_a[z.idx].imag, dSb_m[z.idx].imag),
                       "pf": lambda: (dSf_a[z.idx].real, dSf_m[z.idx].real), "qf": lambda: (dSf_a[z.idx].imag, dSf_m[z.idx].imag),
                       "pt": lambda: (dSt_a[z.idx].real, dSt_m[z.idx].real), "qt": lambda: (dSt_a[z.idx].imag, dSt_m[z.idx].imag)}[z.kind]()
                H[k, :n], H[k, n:] = row
        cols = np.concatenate([self.nonref, n + np.arange(n)])        # the reference angle is fixed
        return H[:, cols]

    # --- estimation --------------------------------------------------------------------------------------------------------------
    def _sparse_jac(self, meas: list[Meas], V):
        code, idx = self._codes(meas)
        return nb.wls_jacobian(self.Ys, self.Yfs, self.Yts, self.f, self.t, self.ref, code, idx, V)[1]

    def _gn(self, meas: list[Meas], max_iter=30, tol=1e-9):
        z = np.array([q.value for q in meas]); w = 1.0 / np.array([q.sigma for q in meas]) ** 2
        if self.backend == "rust":
            code, idx = self._codes(meas)
            try:
                V, ok, it = nb.wls_estimate(self.Ys, self.Yfs, self.Yts, self.f, self.t, self.ref, code, idx, z, np.array([q.sigma for q in meas]),
                                            max_iter, tol)
            except ValueError as e:
                if str(e).startswith("unobservable"):
                    raise Unobservable(f"measurement set does not determine the state ({e})") from e
                raise
            return V, ok, it, z, w
        va = np.zeros(self.n); vm = np.ones(self.n)
        for it in range(1, max_iter + 1):
            V = vm * np.exp(1j * va)
            H = self.jac(meas, V)
            if np.linalg.matrix_rank(H) < H.shape[1]:
                raise Unobservable(f"measurement set does not determine the state (rank {np.linalg.matrix_rank(H)} < {H.shape[1]})")
            r = z - self.h(meas, V)
            sw = np.sqrt(w)
            dx = np.linalg.lstsq(sw[:, None] * H, sw * r, rcond=None)[0]
            va[self.nonref] += dx[:self.n - 1]; vm += dx[self.n - 1:]
            if np.max(np.abs(dx)) < tol:
                V = vm * np.exp(1j * va)
                return V, True, it, z, w
        return vm * np.exp(1j * va), False, max_iter, z, w

    def estimate(self, meas: list[Meas], *, alpha: float = 0.01, lnr_threshold: float = 3.0, remove_bad: bool = True, max_removals: int = 5) -> SEResult:
        import time
        t0 = time.perf_counter()
        meas = list(meas)
        removed: list[Meas] = []
        suspected = False
        while True:
            V, ok, it, z, w = self._gn(meas)
            r = z - self.h(meas, V)
            J = float(np.sum(w * r ** 2))
            dof = len(meas) - (2 * self.n - 1)
            thr = float(stats.chi2.ppf(1 - alpha, dof)) if dof > 0 else float("inf")
            if J <= thr or not remove_bad or len(removed) >= max_removals or dof <= 0:
                return SEResult(V, ok, it, J, dof, thr, suspected or J > thr, removed, r, time.perf_counter() - t0)
            suspected = True
            rn = np.abs(r) / np.sqrt(np.maximum(self._omega_diag(meas, V, w), 1e-30))
            k = int(np.argmax(rn))
            if rn[k] < lnr_threshold:
                return SEResult(V, ok, it, J, dof, thr, True, removed, r, time.perf_counter() - t0)
            removed.append(meas.pop(k))


    def _omega_diag(self, meas: list[Meas], V, w: np.ndarray, block: int = 256) -> np.ndarray:
        """diag of the residual covariance  Omega = R - H G^-1 Hᵀ  (needed for normalised residuals)."""
        if self.backend == "rust":
            from scipy.sparse import diags
            from scipy.sparse.linalg import splu
            H = self._sparse_jac(meas, V).tocsr()
            lu = splu((H.T @ diags(w) @ H).tocsc())
            Ht = H.T.tocsc()
            out = np.empty(H.shape[0])
            for a in range(0, H.shape[0], block):                       # column blocks keep memory at nx x block
                cols = Ht[:, a:a + block].toarray()
                out[a:a + block] = np.einsum("ij,ij->j", cols, lu.solve(cols))
            return 1.0 / w - out
        H = self.jac(meas, V)
        G = H.T @ (w[:, None] * H)
        return 1.0 / w - np.einsum("ij,ji->i", H, np.linalg.solve(G, H.T))


def full_measurement_set(net: Network, v_true: np.ndarray, *, sigma_v=0.004, sigma_pq=0.01, sigma_flow=0.008, rng: np.random.Generator | None = None,
                         noise: bool = True) -> list[Meas]:
    """A complete SCADA-style set (every bus injection P/Q, every branch flow at both ends, every |V|) generated from a known state — test/demo fixture."""
    est = Estimator(net)
    Sb, Sf, St, _, _ = est._terms(v_true)
    rng = rng or np.random.default_rng(0)
    nz = (lambda s: rng.normal(0, s)) if noise else (lambda s: 0.0)
    ms: list[Meas] = []
    for i in range(net.n):
        ms += [Meas("vm", i, abs(v_true[i]) + nz(sigma_v), sigma_v), Meas("p", i, Sb[i].real + nz(sigma_pq), sigma_pq), Meas("q", i, Sb[i].imag + nz(sigma_pq), sigma_pq)]
    for k in range(est.m):
        if net.branch[k, 10] == 0:
            continue
        ms += [Meas("pf", k, Sf[k].real + nz(sigma_flow), sigma_flow), Meas("qf", k, Sf[k].imag + nz(sigma_flow), sigma_flow),
               Meas("pt", k, St[k].real + nz(sigma_flow), sigma_flow), Meas("qt", k, St[k].imag + nz(sigma_flow), sigma_flow)]
    return ms
