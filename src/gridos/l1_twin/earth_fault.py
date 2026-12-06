"""Single-line-to-ground (earth) faults and ground-distance relays on the EHV lines, by symmetrical components.

Networks: positive = negative = the three-phase fault model (`distance_relay.FaultModel`: generators x'd behind pre-fault voltage, constant-impedance loads); zero = lines at
`z0_ratio` x Z1 (default 3.0, no zero-sequence charging), generator step-up transformers as YNd (the line-side winding is grounded star: a shunt x_T to ground at the line-side
bus, nothing through to the generator), the other transformers as YNyn autotransformers (series x_T), loads and generators open for zero sequence; 1e-4 pu tie-down on every bus so
the matrix is never singular. A fault of resistance Rf on phase A at fraction m of line k: I1 = I2 = I0 = V_f / (Z1ff + Z2ff + Z0ff + 3 Rf); the relay sees V_a and I_a (+ k0 residual
compensation) at its end. Ground-distance impedance: Z = V_a / (I_a + k I_r), I_r = 3 I0, k = (Z0L - Z1L) / (3 Z1L)  (exact for a bolted fault on a homogeneous line). Without the
compensation (k = 0) the relay over- or under-reaches by the ratio of Z0L to Z1L — shown in the study.
Mutual coupling (v0.8.1, opt-in `z0m_ratio` > 0): parallel lines (same bus pair) get a zero-sequence mutual impedance Z0M = z0m_ratio x Z1. The coupled group is stamped from its primitive
impedance matrix (inverse = branch admittance), and a fault on a coupled line splits that line in two segments whose mutual with the parallel circuit scales with the segment length. The relay
can add the parallel-line residual (km = Z0M / (3 Z1), `compensate_mutual=True`); with it a bolted fault on a homogeneous double circuit is measured exactly, without it the relay mis-measures
by the mutual term (see `mutual_coupling_study`). Default `z0m_ratio = 0` keeps the pre-0.8.1 behaviour bit-for-bit.
Not modelled: mutual coupling that covers only part of a line's length or involves lines on different bus pairs (e.g. sharing a tower for a stretch), infeed beyond the Zbus solution, CT/VT errors, line asymmetry/transposition,
current reversal, pole-open conditions, autoreclose.
"""
from __future__ import annotations

import cmath

import numpy as np

from .distance_relay import FaultModel, RelaySettings, in_zone, _zline
from .powerflow import BR_B, BR_R, BR_STATUS, BR_X, G_BUS, G_STATUS, Network


class GroundFaultModel(FaultModel):
    def __init__(self, net: Network, xd_prime: float = 0.30, z0_ratio: float = 3.0, kinds: list[str] | None = None, z0m_ratio: float = 0.0):
        super().__init__(net, xd_prime)
        if z0m_ratio < 0 or z0m_ratio >= z0_ratio:
            raise ValueError("z0m_ratio must be in [0, z0_ratio): the coupled zero-sequence impedance matrix has to stay positive definite")
        self.z0_ratio = z0_ratio
        self.z0m_ratio = z0m_ratio
        n = net.n
        if kinds is None:
            from .ne39 import branch_kinds
            kinds = branch_kinds() if net.branch.shape[0] == 46 else ["line"] * net.branch.shape[0]
        self.kinds = kinds
        gen_buses = {int(g[G_BUS]) for g in net.gen if g[G_STATUS] > 0}
        Y0 = np.zeros((n, n), complex)
        self.groups = self._parallel_groups() if z0m_ratio > 0 else []
        self._group_of = {k: gi for gi, g in enumerate(self.groups) for k in g}
        self._group_stamp: list[np.ndarray] = []
        for g in self.groups:
            br = [(self.f[k], self.t[k]) for k in g]
            Zp = self._primitive(g, [], None)
            A = self._incidence(br, n)
            st = A.T @ np.linalg.inv(Zp) @ A
            self._group_stamp.append(st)
            Y0 += st
        for k in range(net.branch.shape[0]):
            if net.branch[k, BR_STATUS] <= 0 or k in self._group_of:
                continue
            f, t = self.f[k], self.t[k]
            z1 = complex(net.branch[k, BR_R], net.branch[k, BR_X])
            if kinds[k] == "line":
                y = 1.0 / (z0_ratio * z1)
                Y0[f, f] += y; Y0[t, t] += y; Y0[f, t] -= y; Y0[t, f] -= y
            else:
                fg, tg = int(net.bus[f, 0]) in gen_buses, int(net.bus[t, 0]) in gen_buses
                if fg != tg:                                           # generator step-up YNd: grounded star on the line side only
                    line_side = t if fg else f
                    Y0[line_side, line_side] += 1.0 / (1j * abs(z1.imag))
                else:                                                  # YNyn autotransformer: passes zero sequence
                    y = 1.0 / (1j * abs(z1.imag))
                    Y0[f, f] += y; Y0[t, t] += y; Y0[f, t] -= y; Y0[t, f] -= y
        Y0 += np.eye(n) * 1e-4
        self.Y0z = Y0

    # ---- zero-sequence mutual coupling (opt-in) ----------------------------------------------------------------------
    def _parallel_groups(self) -> list[list[int]]:
        """Lines (status on, kind 'line') that join the same unordered bus pair form one coupled group; groups of one are not coupled."""
        by: dict = {}
        for k in range(self.net.branch.shape[0]):
            if self.net.branch[k, BR_STATUS] > 0 and self.kinds[k] == "line":
                by.setdefault(frozenset((int(self.f[k]), int(self.t[k]))), []).append(k)
        return [g for g in by.values() if len(g) > 1]

    def _z1(self, k: int) -> complex:
        return complex(self.net.branch[k, BR_R], self.net.branch[k, BR_X])

    def _zm(self, a: int, b: int) -> complex:
        """Zero-sequence mutual between lines a and b in the branch directions f->t of each (sign flips when one is stored reversed)."""
        s = 1.0 if (self.f[a], self.t[a]) == (self.f[b], self.t[b]) else -1.0
        return s * self.z0m_ratio * cmath.sqrt(self._z1(a) * self._z1(b))

    def _primitive(self, group: list[int], others_unused, split: tuple | None) -> np.ndarray:
        """Primitive zero-sequence impedance matrix of a group. With split=(k, m) line k is replaced by two segments (fractions m, 1-m), appended last: [others..., seg1, seg2]."""
        if split is None:
            Z = np.zeros((len(group), len(group)), complex)
            for i, a in enumerate(group):
                for j, b in enumerate(group):
                    Z[i, j] = self.z0_ratio * self._z1(a) if i == j else self._zm(a, b)
            return Z
        k, m = split
        oth = [x for x in group if x != k]
        q = len(oth)
        Z = np.zeros((q + 2, q + 2), complex)
        for i, a in enumerate(oth):
            for j, b in enumerate(oth):
                Z[i, j] = self.z0_ratio * self._z1(a) if i == j else self._zm(a, b)
            zk = self._zm(k, a)
            Z[i, q] = Z[q, i] = m * zk
            Z[i, q + 1] = Z[q + 1, i] = (1 - m) * zk
        Z[q, q] = m * self.z0_ratio * self._z1(k)
        Z[q + 1, q + 1] = (1 - m) * self.z0_ratio * self._z1(k)
        return Z

    @staticmethod
    def _incidence(branches: list[tuple], size: int) -> np.ndarray:
        A = np.zeros((len(branches), size), complex)
        for i, (a, b) in enumerate(branches):
            A[i, a] = 1.0; A[i, b] = -1.0
        return A

    def _y0_with_fault(self, k: int, m: float):
        """Zero-sequence admittance (n+1 nodes) with the faulted coupled line split at fault node n; returns (Y, branches, y_primitive, others)."""
        n = self.net.n
        gi = self._group_of[k]
        g = self.groups[gi]
        Y = np.zeros((n + 1, n + 1), complex)
        Y[:n, :n] = self.Y0z - self._group_stamp[gi]
        oth = [x for x in g if x != k]
        br = [(self.f[x], self.t[x]) for x in oth] + [(self.f[k], n), (n, self.t[k])]
        y = np.linalg.inv(self._primitive(g, None, (k, m)))
        A = self._incidence(br, n + 1)
        Y += A.T @ y @ A
        return Y, A, y, oth

    def _apparent_ground_coupled(self, k: int, m: float, end: str, rf: float, compensate: bool, compensate_mutual: bool) -> tuple[complex, complex]:
        net, n = self.net, self.net.n
        br = net.branch[k]
        z1 = complex(br[BR_R], br[BR_X]); bc = br[BR_B]
        f, t = self.f[k], self.t[k]
        mm = min(max(m, 1e-4), 1 - 1e-4)
        Z1 = np.linalg.inv(self._aug(self.Y, k, mm, z1, bc))
        Y0f, A, y, oth = self._y0_with_fault(k, mm)
        Z0 = np.linalg.inv(Y0f)
        Vf = self.V[f] + mm * (self.V[t] - self.V[f])
        If = Vf / (2 * Z1[n, n] + Z0[n, n] + 3 * rf)
        V1 = np.append(self.V, Vf) - Z1[:, n] * If
        V2 = -Z1[:, n] * If
        V0 = -Z0[:, n] * If
        ib = y @ (A @ V0)                                   # zero-sequence branch currents: [others..., seg1 (f->F), seg2 (F->t)]
        q = len(oth)
        a, frac = (f, mm) if end == "f" else (t, 1 - mm)
        va = V1[a] + V2[a] + V0[a]
        i1 = (V1[a] - V1[n]) / (z1 * frac) + V1[a] * 1j * bc * frac / 4
        i2 = (V2[a] - V2[n]) / (z1 * frac)
        sgn = 1.0 if end == "f" else -1.0                   # currents are taken out of the relay's own bus into the line
        i0 = ib[q] if end == "f" else -ib[q + 1]
        ia = i1 + i2 + i0
        k0 = (self._z0_of(k) - z1) / (3 * z1) if compensate else 0.0
        mut = sum(self._zm(k, x) * sgn * ib[i] for i, x in enumerate(oth)) / z1 if compensate_mutual else 0.0
        return complex(va / (ia + k0 * 3 * i0 + mut)), z1

    def _z0_of(self, k: int) -> complex:
        return self.z0_ratio * self._z1(k)

    def _aug(self, Ybase: np.ndarray, k: int, m: float, z_series: complex, bc: float) -> np.ndarray:
        n = self.net.n
        f, t = self.f[k], self.t[k]
        Y = np.zeros((n + 1, n + 1), complex)
        Y[:n, :n] = Ybase
        z1 = complex(self.net.branch[k, BR_R], self.net.branch[k, BR_X])
        ys = 1.0 / z1
        if bc is not None:                                             # positive/negative: remove the original line (series + half charging at both ends)
            Y[f, f] -= ys + 1j * bc / 2; Y[t, t] -= ys + 1j * bc / 2; Y[f, t] += ys; Y[t, f] += ys
            ysg_base, chg = ys, bc
        else:                                                          # zero: remove the zero-sequence line
            y0 = 1.0 / (self.z0_ratio * z1)
            Y[f, f] -= y0; Y[t, t] -= y0; Y[f, t] += y0; Y[t, f] += y0
            ysg_base, chg = y0, 0.0
        for a, b, frac in ((f, n, m), (n, t, 1 - m)):
            ysg = ysg_base / frac
            for i in (a, b):
                Y[i, i] += ysg + 1j * chg * frac / 4
            Y[a, b] -= ysg; Y[b, a] -= ysg
        return Y

    def apparent_ground(self, k: int, m: float, end: str, rf: float = 0.0, compensate: bool = True, compensate_mutual: bool = False) -> tuple[complex, complex]:
        if k in self._group_of:
            return self._apparent_ground_coupled(k, m, end, rf, compensate, compensate_mutual)
        net, n = self.net, self.net.n
        br = net.branch[k]
        z1 = complex(br[BR_R], br[BR_X]); bc = br[BR_B]
        z0 = self.z0_ratio * z1
        f, t = self.f[k], self.t[k]
        mm = min(max(m, 1e-4), 1 - 1e-4)
        Z1 = np.linalg.inv(self._aug(self.Y, k, mm, z1, bc))
        Z0 = np.linalg.inv(self._aug(self.Y0z, k, mm, z0, None))
        Vf = self.V[f] + mm * (self.V[t] - self.V[f])
        If = Vf / (2 * Z1[n, n] + Z0[n, n] + 3 * rf)                     # I1 = I2 = I0
        V1pre = np.append(self.V, Vf)
        V1 = V1pre - Z1[:, n] * If
        V2 = -Z1[:, n] * If
        V0 = -Z0[:, n] * If
        a, frac = (f, mm) if end == "f" else (t, 1 - mm)
        va = V1[a] + V2[a] + V0[a]
        i1 = (V1[a] - V1[n]) / (z1 * frac) + V1[a] * 1j * bc * frac / 4
        i2 = (V2[a] - V2[n]) / (z1 * frac)
        i0 = (V0[a] - V0[n]) / (z0 * frac)
        ia = i1 + i2 + i0
        k0 = (z0 - z1) / (3 * z1) if compensate else 0.0
        return complex(va / (ia + k0 * 3 * i0)), z1


def ground_clearing(gm: GroundFaultModel, k: int, m: float, s: RelaySettings, rf: float = 0.0, compensate: bool = True, compensate_mutual: bool = False) -> dict:
    zl = _zline(gm.net, k)
    out = {}
    for end in ("f", "t"):
        za, _ = gm.apparent_ground(k, m, end, rf, compensate, compensate_mutual)
        out[end] = (0.0 if False else (s.t1_s if in_zone(za, zl, s.z1_pct, s) else s.t2_s if in_zone(za, zl, s.z2_pct, s) else float("inf")), za)
    ta, tb = out["f"][0], out["t"][0]
    if s.pott:
        if ta == s.t2_s and tb == s.t1_s:
            ta = min(ta, s.t_pott_s)
        if tb == s.t2_s and ta == s.t1_s:
            tb = min(tb, s.t_pott_s)
    return {"t_f": ta, "t_t": tb, "clear_s": max(ta, tb), "z_f": out["f"][1], "z_t": out["t"][1]}


def ground_line_study(net: Network, s: RelaySettings | None = None, rf_frac: float = 0.0, compensate: bool = True, z0_ratio: float = 3.0, step: float = 0.05,
                      lines: list[int] | None = None) -> dict:
    """Earth-fault counterpart of `distance_relay.line_study`: per line the share cleared instantaneously at both ends, the share left to Zone 2, and the share no zone sees."""
    s = s or RelaySettings()
    gm = GroundFaultModel(net, s.xd_prime, z0_ratio)
    ks = lines if lines is not None else [k for k in range(net.branch.shape[0]) if net.branch[k, BR_STATUS] > 0 and gm.kinds[k] == "line"]
    ms = np.arange(step, 1.0, step)
    rows = []
    for k in ks:
        zl = _zline(net, k)
        res = [ground_clearing(gm, k, float(m), s, rf_frac * abs(zl), compensate) for m in ms]
        rows.append({"branch": k, "fast_both_ends": float(np.mean([r["t_f"] == s.t1_s and r["t_t"] == s.t1_s for r in res])),
                     "end_zone_slow": float(np.mean([np.isfinite(r["clear_s"]) and r["clear_s"] >= s.t2_s for r in res])), "unseen": float(np.mean([not np.isfinite(r["clear_s"]) for r in res])),
                     "reach_error_pct": float(np.mean([abs(r["z_f"] / (m * zl) - 1) * 100 for r, m in zip(res, ms)]))})
    return {"rows": rows, "mean_fast_share": round(float(np.mean([r["fast_both_ends"] for r in rows])), 3), "mean_slow_share": round(float(np.mean([r["end_zone_slow"] for r in rows])), 3),
            "mean_unseen": round(float(np.mean([r["unseen"] for r in rows])), 3), "mean_reach_error_pct": round(float(np.mean([r["reach_error_pct"] for r in rows])), 2)}


def add_parallel_circuit(net: Network, k: int, kinds: list[str] | None = None) -> tuple[Network, list[str], int]:
    """Copy of `net` with a second, identical circuit next to line k (a double-circuit line): returns (network, kinds, index of the new branch).
    The pair halves the corridor impedance, so power-flow results change; use it for relay studies, not as a model of an existing corridor."""
    kinds = list(kinds) if kinds is not None else ["line"] * net.branch.shape[0]
    c = net.copy()
    c.branch = np.vstack([c.branch, c.branch[k:k + 1]])
    return c, kinds + ["line"], c.branch.shape[0] - 1


def mutual_coupling_study(net: Network, k: int, kinds: list[str] | None = None, z0m_ratio: float = 1.5, rf_frac: float = 0.0, step: float = 0.05,
                          z0_ratio: float = 3.0) -> dict:
    """Reach error (mean over fault positions, % of the true line impedance) of a ground-distance relay on line k, which must be one circuit of a double circuit
    (`add_parallel_circuit`): (1) no mutual in the model (the pre-0.8.1 assumption), (2) mutual present, relay with k0 only, (3) mutual present, relay with k0 + parallel-line compensation.
    Sign convention: positive = the relay sees the fault farther than it is (under-reach), negative = nearer (over-reach)."""
    s = RelaySettings()
    zl = _zline(net, k)
    ms = np.arange(step, 1.0, step)
    out = {}
    for tag, zr, cm in (("no_mutual_model", 0.0, False), ("mutual_k0_only", z0m_ratio, False), ("mutual_compensated", z0m_ratio, True)):
        gm = GroundFaultModel(net, s.xd_prime, z0_ratio, kinds, z0m_ratio=zr)
        errs = {e: [] for e in ("f", "t")}
        for m in ms:
            for e in ("f", "t"):
                za, _ = gm.apparent_ground(k, float(m), e, rf_frac * abs(zl), True, cm)
                frac = m if e == "f" else 1 - m
                errs[e].append((za / (frac * zl)).real - 1.0)
        allv = np.array(errs["f"] + errs["t"])
        out[tag] = {"mean_signed_error_pct": round(float(np.mean(allv) * 100), 2), "max_abs_error_pct": round(float(np.max(np.abs(allv)) * 100), 2)}
    return {"line": k, "z0m_ratio": z0m_ratio, "rf_frac": rf_frac, **out}
