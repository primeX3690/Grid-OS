"""Layer 4 - wildfire risk and public-safety power shutoff (PSPS) planning for overhead feeders.

Two decisions, kept apart:
1. ``risk``: a per-segment ignition-potential score in [0, 1] from wind gust, relative humidity, dead-fuel moisture and vegetation/clearance, multiplied by exposure. The score is a
   TRANSPARENT HEURISTIC (logistic terms with documented thresholds): it ranks segments and drives settings, but it is not calibrated to any utility's ignition history. Calibration
   needs the utility's outage/ignition records; ``calibrate_threshold`` shows how to pick a threshold from labelled history without claiming a value in advance.
2. ``isolation_plan``: given a radial feeder tree with a switch at the head of every segment, find the switches to open so that every segment above the trip threshold is
   de-energised, at minimum customer impact. Opening a segment's head switch de-energises its whole downstream subtree, so a high-risk segment above many customers costs a lot:
   the plan reports the customers and CRITICAL customers dropped and offers backup (tie to a safe feeder with spare capacity, or local microgrid/battery) before shedding.
Middle settings (``protection_mode``): below the PSPS threshold but elevated, switch to a 'fire-safe' protection mode (reclosing blocked, sensitive earth-fault pickup), which is a
setting recommendation, not an automatic action; the zero-trust gate (l2_mesh.zerotrust) is what would authorise it.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency

from dataclasses import dataclass

import networkx as nx
import numpy as np


def _sig(x: float, mid: float, width: float) -> float:
    return float(1.0 / (1.0 + np.exp(-(x - mid) / width)))


@dataclass
class Segment:
    name: str
    parent: str | None
    customers: int = 0
    critical: int = 0
    gust_ms: float = 0.0
    rh_pct: float = 50.0
    fuel_moisture_pct: float = 12.0
    veg_index: float = 0.5          # 0 = cleared corridor, 1 = dense contact vegetation
    exposure: float = 1.0           # 0..1: bare conductor / old pole / high-fire-threat area
    load_kw: float = 0.0


def risk(s: Segment) -> float:
    wind = _sig(s.gust_ms, 17.0, 3.0)                  # ~ 60 km/h gust midpoint
    dry = _sig(15.0 - s.fuel_moisture_pct, 5.0, 2.5) * _sig(30.0 - s.rh_pct, 5.0, 8.0)       # dry fuel and low humidity
    return float(np.clip(wind * (0.25 + 0.75 * dry) * (0.4 + 0.6 * s.veg_index) * s.exposure, 0.0, 1.0))


def protection_mode(r: float, psps_threshold: float = 0.6, elevated: float = 0.3) -> str:
    return "DE_ENERGISE" if r >= psps_threshold else "FIRE_SAFE_SETTINGS" if r >= elevated else "NORMAL"


def tree(segments: list[Segment]) -> nx.DiGraph:
    g = nx.DiGraph()
    for s in segments:
        g.add_node(s.name, seg=s)
        if s.parent is not None:
            g.add_edge(s.parent, s.name)
    if not nx.is_arborescence(g):
        raise ValueError("feeder must be a radial tree (one root, no loops)")
    return g


def isolation_plan(segments: list[Segment], psps_threshold: float = 0.6, ties: dict[str, float] | None = None, tie_spare_kw: dict[str, float] | None = None) -> dict:
    """``ties``: segment name -> name-of-safe-feeder tie reachable from that segment (re-energise the subtree through it when the safe feeder has ``tie_spare_kw`` spare)."""
    g = tree(segments); seg = {s.name: s for s in segments}
    scores = {n: risk(seg[n]) for n in g}
    high = [n for n in g if scores[n] >= psps_threshold]
    root = next(n for n in g if g.in_degree(n) == 0)
    open_sw: list[str] = []
    for n in high:
        if n == root:
            open_sw.append(n); continue
        if not any(a in open_sw for a in nx.ancestors(g, n)):                 # not already covered from above
            open_sw.append(n)
    # drop switches covered by a higher opened switch
    open_sw = [n for n in open_sw if not any(a in open_sw for a in nx.ancestors(g, n))]
    off: set[str] = set()
    for n in open_sw:
        off |= {n} | nx.descendants(g, n)
    healthy_off = off - set(high)                       # downstream of an opened switch but not itself high risk: candidates for backup supply
    restored, spare = [], dict(tie_spare_kw or {})
    for n in sorted(healthy_off, key=lambda m: -seg[m].critical):
        feeder = (ties or {}).get(n)
        if feeder is None:
            continue
        sub = ({n} | nx.descendants(g, n)) & healthy_off
        kw = sum(seg[m].load_kw for m in sub)
        if spare.get(feeder, 0.0) >= kw and not (sub & set(high)) and not any(m in restored for m in sub):
            spare[feeder] -= kw; restored += sorted(sub)
    still_off = off - set(restored)
    cust = sum(seg[n].customers for n in still_off); crit = sum(seg[n].critical for n in still_off)
    return {"scores": scores, "high_risk": sorted(high), "open_switches": sorted(open_sw), "de_energised": sorted(still_off), "restored_via_tie": sorted(restored),
            "customers_off": cust, "critical_customers_off": crit, "every_high_risk_segment_dead": all(n in off for n in high),
            "modes": {n: protection_mode(scores[n], psps_threshold) for n in g}}


def calibrate_threshold(scores: np.ndarray, ignitions: np.ndarray, max_deenergised_frac: float = 0.05) -> float:
    """Pick the lowest threshold whose de-energised fraction of segment-hours stays within ``max_deenergised_frac`` and that captures the most labelled ignition events.
    ``ignitions`` is 0/1 per segment-hour from the utility's own records; with fewer than a handful of events the result is not meaningful and a ValueError says so."""
    if int(np.sum(ignitions)) < 5:
        raise ValueError("fewer than 5 ignition events in the history: a threshold cannot be calibrated from this")
    best = None
    for th in np.unique(scores)[::-1]:
        frac = float(np.mean(scores >= th))
        if frac > max_deenergised_frac:
            break
        best = (float(th), float(np.sum(ignitions[scores >= th])) / float(np.sum(ignitions)))
    if best is None:
        raise ValueError("no threshold satisfies the shutoff budget")
    return best[0]


def load_ignition_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the utility's own segment-hour history (columns: segment, ts, ignition, gust_ms, rh_pct, fuel_moisture_pct, veg_index, exposure) and return (risk scores, ignition 0/1)
    ready for ``calibrate_threshold``. Rows with a missing weather value are rejected rather than imputed."""
    import csv
    sc, ig = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        need = {"segment", "ts", "ignition", "gust_ms", "rh_pct", "fuel_moisture_pct", "veg_index", "exposure"}
        if not need <= set(rd.fieldnames or []):
            raise ValueError(f"missing columns: {sorted(need - set(rd.fieldnames or []))}")
        for i, r in enumerate(rd, start=2):
            try:
                seg = Segment(r["segment"], None, gust_ms=float(r["gust_ms"]), rh_pct=float(r["rh_pct"]), fuel_moisture_pct=float(r["fuel_moisture_pct"]),
                              veg_index=float(r["veg_index"]), exposure=float(r["exposure"]))
                ig.append(1 if int(r["ignition"]) == 1 else 0)
            except (ValueError, TypeError) as e:
                raise ValueError(f"line {i}: {e}")
            sc.append(risk(seg))
    return np.array(sc), np.array(ig)


# ---------------------------------------------------------------- US pack: high-impedance-fault (HIF) detection + fast islanding
class HifDetector:
    """Arcing HIF detector on one phase current (CT secondary samples). A downed conductor draws only 5-50 A, so it never trips overcurrent; its
    signature is an arc: *new* odd-harmonic (2nd/3rd/5th) content plus broadband inter-harmonic noise and half-cycle asymmetry, all varying randomly.
    Because switching loads (SMPS, VFD) also make harmonics, every feature is measured as a CHANGE against a slowly adapting baseline, and a trip needs
    ``confirm_windows`` consecutive anomalous 4-cycle windows. Honest timing: sub-cycle detection of a 10-30 A arc in a 400 A feeder is not
    physically credible (HIF relays need ~0.2-2 s); what IS sub-cycle is the islanding ACTION once the decision is made (static transfer switch ~4-8 ms)."""

    def __init__(self, fs: float, f0: float = None, cycles_per_window: int = 4, confirm_windows: int = 3, thr: float = 12.0, static_switch_ms: float = 6.0, warmup: int = 8):
        f0 = nominal_frequency() if f0 is None else f0
        self.fs, self.f0, self.cpw, self.confirm, self.thr = fs, f0, cycles_per_window, confirm_windows, thr
        self.n = int(round(cycles_per_window * fs / f0))
        self.base: np.ndarray | None = None
        self.var: np.ndarray | None = None
        self.hits = 0
        self.static_switch_ms, self.warmup = static_switch_ms, warmup
        self.t_window_ms = 1000.0 * self.n / fs

    def features(self, w: np.ndarray) -> np.ndarray:
        n = len(w)
        spec = np.abs(np.fft.rfft(w * np.hanning(n))) / n
        df = self.fs / n
        k = lambda f: int(round(f / df))
        i1 = max(spec[k(self.f0) - 1:k(self.f0) + 2].max(), 1e-9)
        h = [spec[k(m * self.f0) - 1:k(m * self.f0) + 2].max() / i1 for m in (2, 3, 5)]
        inter = np.array([spec[k(m * self.f0 + 0.5 * self.f0)] for m in range(2, 15)]) / i1
        half = len(w) // (2 * self.cpw)
        pos, neg = w[w > 0], w[w < 0]
        asym = abs(pos.mean() + neg.mean()) / (abs(pos.mean()) + abs(neg.mean()) + 1e-9) if len(pos) and len(neg) else 0.0
        return np.array([h[0], h[1], h[2], float(np.sqrt(np.mean(inter ** 2))), asym])

    def update(self, w: np.ndarray) -> dict:
        f = self.features(np.asarray(w, float))[:4]            # 2nd, 3rd, 5th harmonic ratio and inter-harmonic RMS (asymmetry is too noisy to trust alone)
        if self.base is None:
            self._warm = getattr(self, "_warm", [])
            self._warm.append(f)
            if len(self._warm) >= self.warmup:                 # learn the feeder's normal harmonic fingerprint (incl. SMPS/VFD loads)
                W = np.array(self._warm)
                self.base, self.var = W.mean(axis=0), W.var(axis=0)
            return {"score": 0.0, "trip": False, "warming_up": True}
        sigma = np.maximum.reduce([np.sqrt(self.var), 0.25 * np.abs(self.base), np.full(4, 2e-4)])
        z = np.clip((f - self.base) / sigma, 0.0, None)
        score = float(z[1] + 2.0 * z[3] + 0.5 * z[0] + 0.5 * z[2])
        if score > self.thr:
            self.hits += 1
        else:
            self.hits = 0
            a = 0.05                                           # adapt only on normal windows so an arc cannot become the new normal
            d = f - self.base
            self.base = self.base + a * d
            self.var = (1 - a) * self.var + a * d * d
        trip = self.hits >= self.confirm
        return {"score": score, "trip": trip, "detect_latency_ms": self.confirm * self.t_window_ms if trip else None,
                "island_action_ms": self.static_switch_ms if trip else None}


def synth_feeder_current(fs: float, f0: float, seconds: float, i_load: float = 300.0, smps_frac: float = 0.0, arc_a: float = 0.0, arc_start_s: float = 1e9,
                         step_at_s: float = 1e9, step_frac: float = 0.0, seed: int = 0) -> np.ndarray:
    """Test signal: sinusoidal load (+ optional 3rd/5th harmonic SMPS content, load step) with an optional arcing HIF (random-voltage arc, asymmetric)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    scale = np.where(t >= step_at_s, 1.0 + step_frac, 1.0)
    w = 2 * np.pi * f0 * t
    i = i_load * scale * (np.sin(w) + smps_frac * (0.8 * np.sin(3 * w + 0.5) + 0.5 * np.sin(5 * w + 1.0)))
    i += rng.normal(0, 0.002 * i_load, len(t))
    if arc_a > 0:
        v = np.sin(w)
        half = np.floor(2 * f0 * t).astype(int)
        vth = (0.15 + 0.12 * rng.random(half.max() + 2))[half] * np.where(v > 0, 1.0, 1.6)      # random, asymmetric arc voltage per half-cycle
        arc = np.sign(v) * np.clip(np.abs(v) - vth, 0, None) / (1 - vth.mean()) * arc_a
        arc += rng.normal(0, 0.15 * arc_a, len(t)) * (np.abs(arc) > 0)                           # broadband arc noise
        i = i + np.where(t >= arc_start_s, arc, 0.0)
    return i
