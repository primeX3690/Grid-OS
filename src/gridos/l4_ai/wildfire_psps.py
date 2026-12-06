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
