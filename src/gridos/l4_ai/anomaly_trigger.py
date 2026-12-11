"""Layer 3/4 — the Anomaly Trigger A_x.

Triggers (all thresholds configurable, defaults follow the design note):
* RoCoF       — frequency change over a 0.1 s window.  0.2 Hz in 0.1 s (2 Hz/s) acts instantly;
                a slow slide 50 -> 49.5 Hz does not (rate, not level, is what is tested).
* BAND        — frequency outside 50 +- 0.5 Hz for longer than ``band_delay_s`` -> bypass the line/area.
* VCPI        — voltage-collapse proximity index per line (see ``line_vcpi``); WATCH above ``vcpi_watch``,
                ACT above ``vcpi_act``.
* PHASE       — predicted phase-angle deviation (from ``PhaseTracker.predict``) beyond ``phase_deg``.

VCPI definition used here (tested against the exact two-bus nose in tests/test_anomaly_trigger.py):
for a line with series impedance R + jX feeding the received power S_r = P_r + jQ_r at sending-end
voltage V_s, the receiving voltage solves V^4 + (2(P R + Q X) - V_s^2) V^2 + |S_r|^2 |Z|^2 = 0; a real
solution exists iff   VCPI = 2 |S_r| |Z| / (V_s^2 - 2 (P_r R + Q_r X))  <= 1.
VCPI is 0 at no load and exactly 1 at the two-bus nose (constant-power load).  In a meshed network it is
a per-line, local index (the rest of the network is not in the formula), so it is a proximity *screen*;
`loadability_margin` remains the system-level measure.  The older L_mn stability index is available as
`line_lmn` for comparison (it only reaches about 0.7 at the nose for a 0.95 pf load, which is why it is
not used for triggering).  Other published "VCPI" formulas exist; this is the one implemented.
Transformer branches (tap != 1 or phase shift) use the series impedance only: approximate (``vcpi_approx_mask``).
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from gridos.l1_twin.powerflow import (BR_R, BR_STATUS, BR_X, F_BUS, SHIFT, T_BUS, TAP, Network, PFResult)


def line_lmn(net: Network, pf: PFResult) -> np.ndarray:
    """Mohamed-Jasmon-Yusoff L_mn per branch (nan for out-of-service branches); kept for comparison."""
    ids = {int(b): i for i, b in enumerate(net.bus[:, 0])}
    out = np.full(net.branch.shape[0], np.nan)
    for k, br in enumerate(net.branch):
        if br[BR_STATUS] == 0:
            continue
        f, t = ids[int(br[F_BUS])], ids[int(br[T_BUS])]
        # receiving end = the end that receives real power
        if pf.p_from[k] >= 0:
            s, r, qr = f, t, -pf.q_to[k]
        else:
            s, r, qr = t, f, -pf.q_from[k]
        qr_pu = qr / net.base_mva
        x, rr = br[BR_X], br[BR_R]
        theta = math.atan2(x, rr)
        delta = float(np.angle(pf.v[s]) - np.angle(pf.v[r]))
        vs = abs(pf.v[s])
        den = (vs * math.sin(theta - delta)) ** 2
        out[k] = max(0.0, 4.0 * x * qr_pu / den) if den > 1e-12 else np.inf
    return out


def line_vcpi(net: Network, pf: PFResult) -> np.ndarray:
    """Discriminant-based voltage-collapse proximity index per branch (nan if out of service)."""
    ids = {int(b): i for i, b in enumerate(net.bus[:, 0])}
    out = np.full(net.branch.shape[0], np.nan)
    for k, br in enumerate(net.branch):
        if br[BR_STATUS] == 0:
            continue
        f, t = ids[int(br[F_BUS])], ids[int(br[T_BUS])]
        if pf.p_from[k] >= 0:
            s, pr, qr = f, -pf.p_to[k], -pf.q_to[k]
        else:
            s, pr, qr = t, -pf.p_from[k], -pf.q_from[k]
        pr, qr = pr / net.base_mva, qr / net.base_mva
        r, x = br[BR_R], br[BR_X]
        vs2 = abs(pf.v[s]) ** 2
        den = vs2 - 2.0 * (pr * r + qr * x)
        sr = math.hypot(pr, qr)
        out[k] = 2.0 * sr * math.hypot(r, x) / den if den > 1e-9 else np.inf
    return out


def vcpi_approx_mask(net: Network) -> np.ndarray:
    return (np.abs(np.where(net.branch[:, TAP] == 0, 1.0, net.branch[:, TAP]) - 1.0) > 1e-9) | (net.branch[:, SHIFT] != 0)


def bus_vcpi(net: Network, pf: PFResult) -> np.ndarray:
    """Per bus: worst incident-line index (a bus is as close to collapse as its weakest feeder)."""
    ids = {int(b): i for i, b in enumerate(net.bus[:, 0])}
    L = line_vcpi(net, pf)
    out = np.zeros(net.n)
    for k, br in enumerate(net.branch):
        if np.isnan(L[k]):
            continue
        for e in (F_BUS, T_BUS):
            i = ids[int(br[e])]
            out[i] = max(out[i], L[k])
    return out


@dataclass
class Trigger:
    t: float
    kind: str            # ROCOF | BAND | VCPI | PHASE
    level: str           # WATCH | ACT
    where: str
    value: float
    action: str          # INSTANT | REROUTE | SHED | ISLAND | NONE


@dataclass
class TriggerConfig:
    rocof_window_s: float = 0.1
    rocof_df_hz: float = 0.2             # 0.2 Hz within the window == 2 Hz/s
    f_nom: float = _dc_field(default_factory=nominal_frequency)
    band_hz: float = 0.5
    band_delay_s: float = 0.2
    vcpi_watch: float = 0.7
    vcpi_act: float = 0.9
    phase_deg: float = 30.0
    min_quality: float = 0.5             # ignore frequency samples whose estimator quality is lower


class AnomalyTrigger:
    def __init__(self, cfg: TriggerConfig | None = None):
        self.cfg = cfg or TriggerConfig()
        self._hist: dict[str, deque] = {}
        self._out_since: dict[str, float | None] = {}
        self.events: list[Trigger] = []

    def _emit(self, ev: Trigger) -> Trigger:
        self.events.append(ev)
        return ev

    def update_frequency(self, t: float, f: float, where: str = "area", quality: float = 1.0) -> list[Trigger]:
        c, out = self.cfg, []
        if quality < c.min_quality or not math.isfinite(f):
            return out
        h = self._hist.setdefault(where, deque())
        h.append((t, f))
        while h and t - h[0][0] > c.rocof_window_s * 1.5:
            h.popleft()
        # RoCoF over the window: compare with the sample closest to t - window
        ref = None
        for (tt, ff) in h:
            if t - tt >= c.rocof_window_s - 1e-9:
                ref = (tt, ff)
        if ref is not None and abs(f - ref[1]) / max(t - ref[0], 1e-9) * c.rocof_window_s >= c.rocof_df_hz:
            out.append(self._emit(Trigger(t, "ROCOF", "ACT", where, (f - ref[1]) / (t - ref[0]), "INSTANT")))
        if abs(f - c.f_nom) > c.band_hz:
            since = self._out_since.get(where)
            if since is None:
                self._out_since[where] = t
            elif t - since >= c.band_delay_s:
                out.append(self._emit(Trigger(t, "BAND", "ACT", where, f - c.f_nom, "REROUTE")))
        else:
            self._out_since[where] = None
        return out

    def update_vcpi(self, t: float, net: Network, pf: PFResult) -> list[Trigger]:
        c, out = self.cfg, []
        L = line_vcpi(net, pf)
        for k, v in enumerate(L):
            if np.isnan(v):
                continue
            name = f"line{k}:{int(net.branch[k, F_BUS])}-{int(net.branch[k, T_BUS])}"
            if v >= c.vcpi_act:
                out.append(self._emit(Trigger(t, "VCPI", "ACT", name, float(v), "SHED")))
            elif v >= c.vcpi_watch:
                out.append(self._emit(Trigger(t, "VCPI", "WATCH", name, float(v), "NONE")))
        return out

    def update_vcpi_values(self, t: float, values: dict[str, float]) -> list[Trigger]:
        """Same thresholds on a ready-made {line name: VCPI} map (e.g. from a state-estimator)."""
        c, out = self.cfg, []
        for name, v in values.items():
            if v >= c.vcpi_act:
                out.append(self._emit(Trigger(t, "VCPI", "ACT", name, float(v), "SHED")))
            elif v >= c.vcpi_watch:
                out.append(self._emit(Trigger(t, "VCPI", "WATCH", name, float(v), "NONE")))
        return out

    def update_phase(self, t: float, deviations_deg: dict[str, float]) -> list[Trigger]:
        out = []
        for where, d in deviations_deg.items():
            if abs(d) >= self.cfg.phase_deg:
                out.append(self._emit(Trigger(t, "PHASE", "ACT", where, float(d), "REROUTE")))
        return out
