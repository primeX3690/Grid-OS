"""Weighted-least-squares state estimation with bad-data processing — Operational Loop, layer 4 (V4 architecture).

State x = [theta (all buses but the reference), |V| (all buses)].  Measurements: bus P/Q injections, branch P/Q flows (both ends), voltage magnitudes and PMU
angles, each with its standard deviation.  Gauss–Newton on the weighted normal equations with analytic Jacobians (same polar formulation as `l1_twin.powerflow`).

Bad data: chi-square test on J(x̂) (alpha = 0.01) and largest-normalised-residual identification (|r_N| > 3), removing one measurement at a time and re-estimating.
Observability is checked from the rank of the Jacobian; an unobservable measurement set raises instead of returning a number.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from gridos.l1_twin.powerflow import Network, build_ybus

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
    def __init__(self, net: Network):
        self.net = net
        self.n = net.n
        self.Y, self.Yf, self.Yt, self.f, self.t = build_ybus(net)
        self.m = net.branch.shape[0]
        self.ref = int(np.where(net.bus[:, 1] == 3)[0][0])
        self.nonref = np.array([i for i in range(self.n) if i != self.ref])
        self.Cf = np.zeros((self.m, self.n)); self.Ct = np.zeros((self.m, self.n))
        self.Cf[np.arange(self.m), self.f] = 1.0; self.Ct[np.arange(self.m), self.t] = 1.0

    # --- model -------------------------------------------------------------------------------------------------------------------
    def _terms(self, V):
        Sb = V * np.conj(self.Y @ V)
        If, It = self.Yf @ V, self.Yt @ V
        return Sb, V[self.f] * np.conj(If), V[self.t] * np.conj(It), If, It

    def h(self, meas: list[Meas], V) -> np.ndarray:
        Sb, Sf, St, _, _ = self._terms(V)
        out = np.empty(len(meas))
        for k, z in enumerate(meas):
            out[k] = {"vm": lambda: abs(V[z.idx]), "va": lambda: np.angle(V[z.idx]), "p": lambda: Sb[z.idx].real, "q": lambda: Sb[z.idx].imag,
                      "pf": lambda: Sf[z.idx].real, "qf": lambda: Sf[z.idx].imag, "pt": lambda: St[z.idx].real, "qt": lambda: St[z.idx].imag}[z.kind]()
        return out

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
    def _gn(self, meas: list[Meas], max_iter=30, tol=1e-9):
        z = np.array([q.value for q in meas]); w = 1.0 / np.array([q.sigma for q in meas]) ** 2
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
            H = self.jac(meas, V)
            Rm = np.diag(1.0 / w)
            G = H.T @ (w[:, None] * H)
            omega = Rm - H @ np.linalg.solve(G, H.T)
            rn = np.abs(r) / np.sqrt(np.maximum(np.diag(omega), 1e-30))
            k = int(np.argmax(rn))
            if rn[k] < lnr_threshold:
                return SEResult(V, ok, it, J, dof, thr, True, removed, r, time.perf_counter() - t0)
            removed.append(meas.pop(k))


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
