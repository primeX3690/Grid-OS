"""Live-feed replay with RANDOM events (design note: "the video data is scripted: prepare for random live feeder data, such as real theft or a fault").

A generated feeder feed (15-minute meter intervals, slow, lossy) with events drawn at random times and places: theft that starts on a random feeder with a random size, meter
outages (missing intervals), duplicated / out-of-order delivery, a feeder fault (zero flow for some intervals) and nothing at all (the control run). The pipeline is the centralised
core: ingest gateway -> VEE -> mask -> differential balance (rolling window), run once per simulated day. Measured over many seeds: detection rate by theft size, delay from onset,
false alarms on event-free runs and on runs with only data loss / faults. The point is that results are NOT scripted: change the seed, the events move.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridos.dataplane.ingest_gateway import IngestGateway, Reading
from gridos.l5_intel.ami_vee import estimate, usable_mask, validate
from gridos.l5_intel.differential import GridTree, Node, analyse, technical_loss_kwh

PER_DAY = 96


def make_tree(n_feeders: int = 3, dts: int = 6) -> GridTree:
    t = GridTree(); t.add(Node("sub", None, 0.2, r_ohm=0.6, kv=11, pf=0.9))
    for f in range(n_feeders):
        t.add(Node(f"f{f}", "sub", 0.5, r_ohm=1.2, kv=11, pf=0.9))
        for d in range(dts):
            t.add(Node(f"d{f}{d}", f"f{f}", 1.0))
    return t


@dataclass
class Event:
    kind: str                 # theft | meter_outage | feeder_fault | none
    feeder: int = -1
    start: int = 0
    length: int = 0
    frac: float = 0.0         # theft size as a fraction of the feeder's energy


def draw_events(rng: np.random.Generator, days: int, n_feeders: int, theft: bool = True, data_loss: bool = True, fault: bool = True) -> list[Event]:
    ev = []
    if theft:
        ev.append(Event("theft", int(rng.integers(n_feeders)), int(rng.integers(2, days // 2)) * PER_DAY + int(rng.integers(PER_DAY)), 0, float(rng.choice([0.01, 0.02, 0.04, 0.08, 0.15]))))
    if data_loss:
        for _ in range(int(rng.integers(1, 4))):
            ev.append(Event("meter_outage", int(rng.integers(n_feeders)), int(rng.integers(days * PER_DAY - 40)), int(rng.integers(2, 30))))
    if fault:
        ev.append(Event("feeder_fault", int(rng.integers(n_feeders)), int(rng.integers(PER_DAY, days * PER_DAY - 20)), int(rng.integers(4, 12))))
    return ev


def run(seed: int, days: int = 14, n_feeders: int = 3, dts: int = 6, theft: bool = True, data_loss: bool = True, fault: bool = True, window_days: int = 3) -> dict:
    rng = np.random.default_rng(seed); tree = make_tree(n_feeders, dts); N = days * PER_DAY
    ev = draw_events(rng, days, n_feeders, theft, data_loss, fault)
    base = {f"d{f}{d}": 40 * rng.uniform(0.7, 1.4) + 15 * np.sin(np.arange(N) * 2 * np.pi / PER_DAY - 1.5) + rng.normal(0, 1.2, N) for f in range(n_feeders) for d in range(dts)}
    e = dict(base)
    for f in range(n_feeders):
        ein = sum(base[f"d{f}{d}"] for d in range(dts)); e[f"f{f}"] = ein + technical_loss_kwh(ein, tree.nodes[f"f{f}"], 0.25)
    for x in ev:
        if x.kind == "theft":
            e[f"f{x.feeder}"][x.start:] += x.frac * e[f"f{x.feeder}"][x.start:]
    s = sum(e[f"f{f}"] for f in range(n_feeders)); e["sub"] = s + technical_loss_kwh(s, tree.nodes["sub"], 0.25)
    # feeder fault: the feeder carries nothing, the DTs behind it too (both sides agree)
    for x in ev:
        if x.kind == "feeder_fault":
            for key in [f"f{x.feeder}"] + [f"d{x.feeder}{d}" for d in range(dts)]:
                e[key][x.start:x.start + x.length] = 0.0
    # delivery: the ingest gateway sees duplicates and out-of-order arrivals; meter outages drop intervals
    gw = IngestGateway(reorder_window_s=1.0, stale_s=1e9)
    series = {}; flags = {}
    for key, arr in e.items():
        dropped = np.zeros(N, bool)
        for x in ev:
            if x.kind == "meter_outage" and (key.startswith(f"d{x.feeder}") or key == f"f{x.feeder}"):
                dropped[x.start:x.start + x.length] = True
        got = np.full(N, np.nan)
        order = rng.permutation(N) if rng.random() < 0.5 else np.arange(N)
        for i in order:
            if dropped[i]:
                continue
            gw.push(Reading(key, float(i * 900), float(arr[i]), "kWh", float(i * 900) + 5.0), now=float(i * 900) + 5.0)
            if rng.random() < 0.02:
                gw.push(Reading(key, float(i * 900), float(arr[i]), "kWh", float(i * 900) + 7.0), now=float(i * 900) + 7.0)         # a duplicate: must be rejected
            got[i] = arr[i]
        v, fl = validate(got, max_kwh=1e6, stuck_n=10_000)
        v2, fl2 = estimate(np.where(np.isnan(got), np.nan, v), np.where(np.isnan(got), "invalid", ""))
        series[key], flags[key] = v2, fl2
    # daily pipeline: rolling window, masked intervals removed from both sides of the balance
    first = {}
    for day in range(window_days, days + 1):
        lo, hi = (day - window_days) * PER_DAY, day * PER_DAY
        win = {k: v[lo:hi].copy() for k, v in series.items()}
        for f in range(n_feeders):
            keys = [f"f{f}"] + [f"d{f}{d}" for d in range(dts)]
            bad = np.zeros(hi - lo, bool)
            for k in keys:
                bad |= ~usable_mask(flags[k][lo:hi])
            for k in keys:
                win[k][bad] = 0.0
        sub_keys = ["sub"] + [f"f{f}" for f in range(n_feeders)]
        for f in range(n_feeders):
            pass
        for fnd in analyse(tree, win, dt_h=0.25, window=min(PER_DAY * window_days, hi - lo), k=4.0):
            if fnd.node.startswith("f") and fnd.node not in first:
                first[fnd.node] = day
    theft_ev = next((x for x in ev if x.kind == "theft"), None)
    out = {"seed": seed, "events": ev, "flagged": first, "duplicates_rejected": gw.rejects.get("duplicate", 0), "accepted": gw.accepted, "latency": gw.latency_stats()}
    if theft_ev is not None:
        fn = f"f{theft_ev.feeder}"
        onset_day = theft_ev.start / PER_DAY
        out["detected"] = fn in first; out["delay_days"] = (first[fn] - onset_day) if fn in first else None; out["theft_frac"] = theft_ev.frac
    out["false_flags"] = [k for k in first if not (theft_ev and k == f"f{theft_ev.feeder}")]
    return out


def campaign(seeds: range, **kw) -> dict:
    res = [run(s, **kw) for s in seeds]
    by = {}
    for r in res:
        if "theft_frac" in r:
            b = by.setdefault(r["theft_frac"], {"n": 0, "det": 0, "delays": []})
            b["n"] += 1; b["det"] += int(r["detected"])
            if r["delay_days"] is not None:
                b["delays"].append(r["delay_days"])
    summary = {f: {"runs": b["n"], "detected": b["det"], "median_delay_days": (float(np.median(b["delays"])) if b["delays"] else None)} for f, b in sorted(by.items())}
    return {"by_theft_fraction": summary, "false_flag_runs": sum(1 for r in res if r["false_flags"]), "runs": len(res), "duplicates_rejected": sum(r["duplicates_rejected"] for r in res)}
