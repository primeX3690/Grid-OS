"""Dual-zone distance relays (mho or quadrilateral) on the EHV lines: reach, clearing time, coordination and load-encroachment studies.

Settings (published practice: ERPC/CEA, see data/real/provenance.json `in.relay_zones`): Zone 1 = 80 % of the line, instantaneous (< 20 ms); Zone 2 = 120 % of the
line, time-delayed 300 ms (coordinated backup; a CTI of 150 ms = breaker 60 ms + reset 30 ms + safety 60 ms is added where Zone 2 reaches past the adjacent line's
Zone 1). A permissive-overreach scheme (POTT) trips an end on Zone 2 pick-up as soon as the remote end's Zone 1 permissive arrives (default 45 ms).
Apparent impedance: pre-fault state from the AC power flow; generators as x'd = 0.30 pu behind their pre-fault voltage, loads as constant impedance; a three-phase
fault of resistance Rf at fraction m along the line is solved on the network with the line split at the fault point (Zbus); the relay sees V_bus / I_line. Fault
resistance and infeed therefore make the relay under-reach, as in practice. Limits: positive sequence, three-phase faults only (no earth-fault compensation, no
mutual coupling, no CT/VT errors, no power-swing blocking).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .powerflow import BR_B, BR_R, BR_STATUS, BR_X, F_BUS, G_BUS, G_STATUS, PD, PMAX, QD, RATE_B, T_BUS, Network, ac_power_flow, build_ybus


@dataclass
class RelaySettings:
    z1_pct: float = 80.0
    z2_pct: float = 120.0
    t1_s: float = 0.020
    t2_s: float = 0.300
    characteristic: str = "mho"          # mho | quad
    quad_r_reach_x: float = 2.0          # quadrilateral resistive reach as a multiple of the zone reactance reach
    pott: bool = False
    t_pott_s: float = 0.045
    cti_s: float = 0.150
    xd_prime: float = 0.30


def _zline(net: Network, k: int) -> complex:
    return complex(net.branch[k, BR_R], net.branch[k, BR_X])


def in_zone(z_app: complex, z_line: complex, pct: float, s: RelaySettings) -> bool:
    reach = z_line * pct / 100.0
    if s.characteristic == "mho":
        return abs(z_app - reach / 2) <= abs(reach) / 2 + 1e-12
    zr = z_app * np.exp(-1j * np.angle(z_line))                      # rotate so the line lies on the +real axis: real = along the line, imag = across it (resistive)
    x_reach = abs(reach)
    return -1e-12 <= zr.real <= x_reach and abs(zr.imag) <= s.quad_r_reach_x * x_reach


class FaultModel:
    """Pre-fault state of a network, with a fast three-phase fault solution at any point of any line."""

    def __init__(self, net: Network, xd_prime: float = 0.30):
        self.net = net
        self.pf = ac_power_flow(net)
        self.V = self.pf.v
        self.Y0, _, _, self.f, self.t = build_ybus(net)
        n = net.n
        Y = self.Y0.copy()
        ix = {int(b): i for i, b in enumerate(net.bus[:, 0])}
        for g in net.gen:
            if g[G_STATUS] > 0:
                mva = max(g[PMAX] / 0.9, 10.0)
                Y[ix[int(g[G_BUS])], ix[int(g[G_BUS])]] += 1.0 / (1j * xd_prime * 100.0 / mva)
        for i in range(n):                                            # constant-impedance loads at the pre-fault voltage
            s = (net.bus[i, PD] + 1j * net.bus[i, QD]) / net.base_mva
            if abs(s) > 0:
                Y[i, i] += np.conj(s) / abs(self.V[i]) ** 2
        self.Y = Y

    def apparent(self, k: int, m: float, end: str, rf: float = 0.0) -> tuple[complex, complex]:
        """(Z seen by the relay at `end` ('f' or 't') of line k for a fault at fraction m from the 'f' end, Z of the whole line)."""
        net, n = self.net, self.net.n
        br = net.branch[k]
        z = complex(br[BR_R], br[BR_X]); bc = br[BR_B]
        f, t = self.f[k], self.t[k]
        ys = 1.0 / z
        Y = np.zeros((n + 1, n + 1), complex)
        Y[:n, :n] = self.Y
        Y[f, f] -= ys + 1j * bc / 2; Y[t, t] -= ys + 1j * bc / 2; Y[f, t] += ys; Y[t, f] += ys     # remove line k
        mm = min(max(m, 1e-4), 1 - 1e-4)
        for a, b, frac in ((f, n, mm), (n, t, 1 - mm)):                                              # re-insert it as two segments through the fault bus
            ysg = ys / frac
            for i, j in ((a, a), (b, b)):
                Y[i, j] += ysg + 1j * bc * frac / 4
            Y[a, b] -= ysg; Y[b, a] -= ysg
        Z = np.linalg.inv(Y)
        Vf = self.V[f] + mm * (self.V[t] - self.V[f])
        If = Vf / (Z[n, n] + rf)
        Vpost = np.append(self.V, Vf) - Z[:, n] * If
        if end == "f":
            va, seg, frac = Vpost[f], mm, mm
        else:
            va, seg, frac = Vpost[t], 1 - mm, 1 - mm
        i_line = (va - Vpost[n]) / (z * frac) + va * 1j * bc * frac / 4
        return complex(va / i_line), z


def trip_time(z_app: complex, z_line: complex, s: RelaySettings) -> float:
    if in_zone(z_app, z_line, s.z1_pct, s):
        return s.t1_s
    if in_zone(z_app, z_line, s.z2_pct, s):
        return s.t2_s
    return float("inf")


def clearing_time(fm: FaultModel, k: int, m: float, s: RelaySettings, rf: float = 0.0) -> dict:
    za, zl = fm.apparent(k, m, "f", rf)
    zb, _ = fm.apparent(k, m, "t", rf)
    ta, tb = trip_time(za, zl, s), trip_time(zb, zl, s)
    if s.pott:                                                       # permissive overreach: Z2 pick-up + remote Z1 permissive
        if ta == s.t2_s and tb == s.t1_s:
            ta = min(ta, s.t_pott_s)
        if tb == s.t2_s and ta == s.t1_s:
            tb = min(tb, s.t_pott_s)
    return {"t_f": ta, "t_t": tb, "clear_s": max(ta, tb), "z_f": za, "z_t": zb}


def line_study(net: Network, s: RelaySettings | None = None, rf_frac: float = 0.0, step: float = 0.05, lines: list[int] | None = None) -> dict:
    """Per line: share of the line cleared instantaneously at both ends, share cleared only by Zone 2 at one end (end zones), worst clearing time, and a dead
    zone (share not seen by any zone at one end — only with fault resistance). rf_frac: fault resistance as a multiple of |Z_line|."""
    s = s or RelaySettings()
    fm = FaultModel(net, s.xd_prime)
    ks = lines if lines is not None else [k for k in range(net.branch.shape[0]) if net.branch[k, BR_STATUS] > 0]
    ms = np.arange(step, 1.0, step)
    rows = []
    for k in ks:
        zl = _zline(net, k)
        res = [clearing_time(fm, k, float(m), s, rf_frac * abs(zl)) for m in ms]
        both_fast = np.mean([r["t_f"] == s.t1_s and r["t_t"] == s.t1_s for r in res])
        slow = np.mean([max(r["t_f"], r["t_t"]) >= s.t2_s and np.isfinite(max(r["t_f"], r["t_t"])) for r in res])
        none = np.mean([not np.isfinite(max(r["t_f"], r["t_t"])) for r in res])
        rows.append({"branch": k, "z_pu": round(abs(zl), 5), "fast_both_ends": round(float(both_fast), 3), "end_zone_slow": round(float(slow), 3), "unseen": round(float(none), 3),
                     "worst_clear_s": max(r["clear_s"] for r in res)})
    return {"settings": s, "rows": rows, "mean_fast_share": round(float(np.mean([r["fast_both_ends"] for r in rows])), 3),
            "mean_slow_share": round(float(np.mean([r["end_zone_slow"] for r in rows])), 3)}


def zone2_coordination(net: Network, s: RelaySettings | None = None) -> dict:
    """Zone 2 (120 %) of line L1 reaches 0.2 |Z_L1| into every adjacent line L2 beyond the remote bus. If that exceeds L2's own Zone 1 (80 %), both Zone 2 timers
    run together and selectivity is lost unless t2(L1) >= t2(L2) + CTI. Returns the conflicts and the Zone 2 time those relays need."""
    s = s or RelaySettings()
    m = net.branch.shape[0]
    f, t = net.branch[:, F_BUS].astype(int), net.branch[:, T_BUS].astype(int)
    zl = np.abs(net.branch[:, BR_R] + 1j * net.branch[:, BR_X])
    ext = (s.z2_pct - 100.0) / 100.0
    out = []
    for a in range(m):
        for end_bus in (f[a], t[a]):                                   # relay at the far end looking toward `end_bus`' neighbours
            for b in range(m):
                if b != a and end_bus in (f[b], t[b]) and zl[b] > 0:
                    reach_into = ext * zl[a] / zl[b]
                    if reach_into > s.z1_pct / 100.0:
                        out.append({"relay_line": a, "adjacent_line": b, "z2_reach_into_adjacent": round(float(reach_into), 2), "needs_t2_s": s.t2_s + s.cti_s})
    return {"conflicts": out, "n_lines": m, "lines_with_conflict": sorted({c["relay_line"] for c in out}), "recommended_t2_s": s.t2_s + s.cti_s}


def load_encroachment(net: Network, s: RelaySettings | None = None, v_min: float = 0.90, pf: float = 0.90) -> dict:
    """Does the emergency-rating load (RATE_B at v_min, power factor pf) fall inside the Zone 2 characteristic? Those lines need a load blinder / smaller Zone 2."""
    s = s or RelaySettings()
    out = []
    phi = np.arccos(pf)
    for k in range(net.branch.shape[0]):
        zl = _zline(net, k)
        zload = v_min ** 2 / (net.branch[k, RATE_B] / net.base_mva) * np.exp(1j * phi)
        if in_zone(zload, zl, s.z2_pct, s):
            out.append({"branch": k, "z_load_pu": round(abs(zload), 4), "z2_reach_pu": round(abs(zl) * s.z2_pct / 100, 4)})
    return {"encroaching": out, "count": len(out)}
