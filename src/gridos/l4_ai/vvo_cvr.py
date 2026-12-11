"""Closed-loop Volt-VAR Optimisation (VVO) and Conservation Voltage Reduction (CVR) on an UNBALANCED three-phase radial feeder.

Network solve: per-unit forward/backward sweep with full 3x3 (a,b,c) segment impedance matrices (mutual coupling), constant-power loads
modulated by a ZIP-like voltage exponent (CVR factor), switched capacitor banks, and IEEE 1547-2018 volt-var smart-inverter curves
(Category B default points). Decision variables: OLTC tap (+/-16 x 0.625%), per-bank capacitor steps and the inverter curve choice.
Objective: minimise substation real power (= I2R loss + CVR demand reduction) subject to ANSI C84.1 Range A (0.95-1.05 pu) on every
phase of every node. Search is exhaustive for small decision spaces and coordinate-descent otherwise.
Limits: not a three-phase unbalanced *transformer* model, no regulators in series along the feeder, loads are constant-power*V^a (no
motor dynamics), and exponents are assumed, not measured: calibrate them with a CVR pilot before claiming savings.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

A = np.exp(-2j * np.pi / 3)
V_ABC = np.array([1.0, A, A * A])


@dataclass
class Feeder:
    parent: list                       # parent[0] = -1 (substation)
    z_pu: list                         # z_pu[i]: 3x3 complex pu impedance of segment parent->i (i>=1); z_pu[0] unused
    p_pu: np.ndarray                   # (n,3) real load per phase at V=1 pu
    q_pu: np.ndarray                   # (n,3)
    s_base_mva: float = 1.0            # per-phase base used for pu
    alpha_p: float = 0.8               # P ~ V^alpha_p   (CVR factor ~0.8 for typical mixed load - assumption)
    alpha_q: float = 2.5
    banks: list = field(default_factory=list)       # (node, kvar_per_phase_per_step, max_steps)
    inverters: list = field(default_factory=list)   # (node, phase, kva)
    order: list = field(default_factory=list)

    def __post_init__(self):
        self.n = len(self.parent)
        self.p_pu = np.asarray(self.p_pu, float); self.q_pu = np.asarray(self.q_pu, float)
        # topological order (parents before children is guaranteed by construction i > parent)
        assert all(self.parent[i] < i for i in range(1, self.n))


def volt_var_1547(v: float, q_pu_of_kva: float = 0.44, pts=(0.92, 0.98, 1.02, 1.08)) -> float:
    """IEEE 1547-2018 Cat B default: + (inject) below V2, - (absorb) above V3, linear ramps; returns Q/kVA, injection positive."""
    v1, v2, v3, v4 = pts
    if v <= v1:
        return q_pu_of_kva
    if v < v2:
        return q_pu_of_kva * (v2 - v) / (v2 - v1)
    if v <= v3:
        return 0.0
    if v < v4:
        return -q_pu_of_kva * (v - v3) / (v4 - v3)
    return -q_pu_of_kva


def solve(fd: Feeder, tap: int = 0, steps: tuple = (), vvc_inverters: bool = True, iters: int = 40, tol: float = 1e-8) -> dict:
    n = fd.n
    vh = (1.0 + 0.00625 * tap) * V_ABC
    V = np.tile(vh, (n, 1)).astype(complex)
    cap_q = np.zeros((n, 3))
    for (node, kvar, _), k in zip(fd.banks, steps or [0] * len(fd.banks)):
        cap_q[node] += k * kvar / 1000.0 / fd.s_base_mva
    children_order = list(range(n - 1, 0, -1))
    for _ in range(iters):
        mag = np.abs(V)
        S = fd.p_pu * mag ** fd.alpha_p + 1j * (fd.q_pu * mag ** fd.alpha_q - cap_q * mag ** 2)
        for node, ph, kva in fd.inverters:
            q = volt_var_1547(float(mag[node, ph])) if vvc_inverters else 0.0
            S[node, ph] -= 1j * q * kva / 1000.0 / fd.s_base_mva
        I_inj = np.conj(S / np.where(np.abs(V) < 1e-6, 1e-6, V))
        I_seg = I_inj.copy()
        for i in children_order:
            I_seg[fd.parent[i]] += I_seg[i]
        Vn = V.copy(); Vn[0] = vh
        for i in range(1, n):
            Vn[i] = Vn[fd.parent[i]] - fd.z_pu[i] @ I_seg[i]
        d = np.max(np.abs(Vn - V)); V = Vn
        if d < tol:
            break
    loss = 0.0
    for i in range(1, n):
        loss += float(np.real(np.sum((fd.z_pu[i] @ I_seg[i]) * np.conj(I_seg[i]))))
    head_p = float(np.real(np.sum(V[0] * np.conj(I_seg[0]))))
    vm = np.abs(V[1:])
    return {"V": V, "vmin": float(vm.min()), "vmax": float(vm.max()), "head_mw": head_p * fd.s_base_mva, "loss_mw": loss * fd.s_base_mva,
            "load_mw": float(np.sum(fd.p_pu * np.abs(V) ** fd.alpha_p) * fd.s_base_mva), "converged": bool(d < 1e-6)}


def optimise(fd: Feeder, vmin: float = 0.95, vmax: float = 1.05, taps=range(-16, 17), vvc_inverters: bool = True) -> dict:
    base = solve(fd, 0, tuple(0 for _ in fd.banks), False)
    ranges = [range(mx + 1) for (_, _, mx) in fd.banks]
    combos = list(itertools.product(*ranges)) or [()]
    best = None
    def score(r):
        viol = max(0.0, vmin - r["vmin"]) + max(0.0, r["vmax"] - vmax)
        return r["head_mw"] + 1e3 * viol
    if len(combos) * len(list(taps)) <= 4000:
        cand = ((t, c) for t in taps for c in combos)
    else:                                    # coordinate descent
        cur_t, cur_c = 0, tuple(0 for _ in fd.banks)
        for _ in range(3):
            cur_t = min(taps, key=lambda t: score(solve(fd, t, cur_c, vvc_inverters)))
            for b in range(len(fd.banks)):
                cur_c = min((cur_c[:b] + (k,) + cur_c[b + 1:] for k in ranges[b]), key=lambda c: score(solve(fd, cur_t, c, vvc_inverters)))
        cand = [(cur_t, cur_c)]
    for t, c in cand:
        r = solve(fd, t, c, vvc_inverters)
        s = score(r)
        if best is None or s < best[0]:
            best = (s, t, c, r)
    _, t, c, r = best
    ok = r["vmin"] >= vmin - 1e-9 and r["vmax"] <= vmax + 1e-9
    d_p = 100.0 * (base["head_mw"] - r["head_mw"]) / base["head_mw"]
    d_v = 100.0 * (np.mean(np.abs(base["V"][1:])) - np.mean(np.abs(r["V"][1:]))) / np.mean(np.abs(base["V"][1:]))
    return {"tap": t, "bank_steps": c, "feasible": bool(ok), "baseline": base, "optimised": r, "demand_reduction_pct": d_p,
            "loss_reduction_pct": 100.0 * (base["loss_mw"] - r["loss_mw"]) / max(base["loss_mw"], 1e-12), "cvr_factor": d_p / d_v if abs(d_v) > 1e-9 else float("nan")}


def demo_feeder(n: int = 14, seed: int = 0, unbalance: float = 0.35, heavy: float = 1.0) -> Feeder:
    """Synthetic 11 kV-class feeder, per-unit on 1 MVA/phase base, with phase-unbalanced loading and a sag at the far end."""
    rng = np.random.default_rng(seed)
    parent = [-1] + [max(0, i - 1 - (1 if (i % 5 == 0) else 0)) for i in range(1, n)]
    zs = 0.012 * np.eye(3) + 0.004 * (np.ones((3, 3)) - np.eye(3)); xs = 0.020 * np.eye(3) + 0.008 * (np.ones((3, 3)) - np.eye(3))
    z = [None] + [(zs + 1j * xs) * rng.uniform(0.8, 1.3) for _ in range(1, n)]
    ph = np.array([1.0 + unbalance, 1.0, 1.0 - unbalance])
    p = np.array([[0.0] * 3] + [list(rng.uniform(0.04, 0.09, 1) * ph * heavy) for _ in range(1, n)])
    q = p * 0.4
    return Feeder(parent, z, p, q, banks=[(n // 2, 100.0, 4), (n - 1, 100.0, 3)], inverters=[(n - 2, 0, 150.0), (n - 3, 2, 150.0)])
