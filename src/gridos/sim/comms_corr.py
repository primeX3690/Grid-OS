"""Correlated communications loss: whole feeders go dark together (data-concentrator, backhaul or storm damage), usually where the
physical event is. Compares aggregate-demand estimators under independent vs feeder-correlated loss at the same dark fraction, and
models the re-association storm that follows when the dark period outlasts the meters' DLMS inactivity timeout.
"""
from __future__ import annotations

import heapq

import numpy as np

from .scale import MeterFleet


def estimator_study(n: int = 200_000, feeders: int = 200, losses=(0.05, 0.1, 0.2, 0.4), trials: int = 100, event_frac: float = 0.2,
                    event_multiplier: float = 0.5, share_dark_in_event: float = 0.6, window: int = 3, scada_availability: float = 0.7,
                    seed: int = 0) -> dict:
    """A regional event (storm: load in `event_frac` of the feeders drops to `event_multiplier` of normal) that also causes the comms loss.
    Same overall dark fraction in both modes; in 'correlated' mode whole feeders are dark and `share_dark_in_event` of them are in the event region.
    Estimators of total demand: raw sum, baseline fill, global-ratio fill, regional-ratio fill (lit neighbours within +-window feeders),
    and feeder-head SCADA (independent path, available with probability scada_availability, 1 % noise) for dark feeders else regional."""
    fleet = MeterFleet(n, feeders, seed)
    hour, f = 19.0, 50.0
    truth0 = fleet.gross_kw(hour, f).astype(np.float64)
    base = (fleet._expected(hour, f) * fleet.model_err).astype(np.float64)
    ev_n = max(1, int(round(event_frac * feeders)))
    ev_start = feeders // 3
    in_event = np.zeros(feeders, bool); in_event[ev_start:ev_start + ev_n] = True
    mult = np.where(in_event, event_multiplier, 1.0)[fleet.shard]
    truth = truth0 * mult
    sh = fleet.shard
    T_f = np.bincount(sh, truth, feeders); B_f = np.bincount(sh, base, feeders)
    total = truth.sum()
    rng = np.random.default_rng(seed + 11)
    kern = np.ones(2 * window + 1)

    def estimators(R_f, BR_f, BM_f, dark_f):
        raw = R_f.sum()
        e1 = raw + BM_f.sum()
        g = R_f.sum() / max(BR_f.sum(), 1e-9)
        e2 = raw + g * BM_f.sum()
        num = np.convolve(R_f, kern, "same"); den = np.convolve(BR_f, kern, "same")
        ratio_f = np.where(den > 0, num / np.where(den > 0, den, 1), g)
        e3 = raw + (ratio_f * BM_f).sum()
        has = rng.random(feeders) < scada_availability
        scada = T_f * (1 + rng.normal(0, 0.01, feeders))
        e4 = raw + np.where(dark_f & has, scada, ratio_f * BM_f).sum()
        return {"raw": raw, "baseline_fill": e1, "global_ratio_fill": e2, "regional_ratio_fill": e3, "scada_fill": e4}

    names = ["raw", "baseline_fill", "global_ratio_fill", "regional_ratio_fill", "scada_fill"]
    out: dict = {"independent": [], "correlated": [], "event": {"feeders": ev_n, "multiplier": event_multiplier, "share_of_demand_pct": round(float(T_f[in_event].sum() / total * 100), 1)}}
    for p in losses:
        for mode in ("independent", "correlated"):
            errs = {k: [] for k in names}; dark_frac = []
            p_in = min(1.0, share_dark_in_event * p / event_frac); p_out = min(1.0, (1 - share_dark_in_event) * p / (1 - event_frac))
            for _ in range(trials):
                if mode == "independent":
                    got = rng.random(n) >= p
                    dark_f = np.zeros(feeders, bool)
                else:
                    dark_f = rng.random(feeders) < np.where(in_event, p_in, p_out)
                    got = ~dark_f[sh]
                R_f = np.bincount(sh, truth * got, feeders); BR_f = np.bincount(sh, base * got, feeders); BM_f = B_f - BR_f
                dark_f_eff = dark_f if mode == "correlated" else np.zeros(feeders, bool)
                e = estimators(R_f, BR_f, BM_f, dark_f_eff)
                for k in names:
                    errs[k].append((e[k] - total) / total * 100)
                dark_frac.append(1 - got.mean())
            out[mode].append({"loss": p, "dark_fraction_mean": round(float(np.mean(dark_frac)), 3),
                              **{k: {"bias_pct": round(float(np.mean(v)), 2), "rmse_pct": round(float(np.sqrt(np.mean(np.square(v)))), 2),
                                     "p95_abs_pct": round(float(np.percentile(np.abs(v), 95)), 2)} for k, v in errs.items()}})
    return out


def reassociation_storm(n_meters: int = 1000, dark_s: float = 300.0, inactivity_s: float = 120.0, concurrency: int = 20, rtt_s: float = 0.4,
                        p_loss: float = 0.1, hls: bool = True, max_tries: int = 3, seed: int = 0) -> dict:
    """The feeder comes back. If it was dark longer than the inactivity timeout every meter has dropped its association and the head-end
    must redo AARQ/AARE (+ the HLS ACTION) before its first read; otherwise a read is enough. `concurrency` associations run in parallel
    (a data-concentrator limit); each exchange fails with probability 1-(1-p)^2 and costs a 2 x RTT timeout; a meter that exhausts
    `max_tries` on one exchange is retried at the back of the queue."""
    rng = np.random.default_rng(seed)
    needs_assoc = dark_s > inactivity_s
    steps = (3 if hls else 2) if needs_assoc else 1               # AARQ + [ACTION] + GET   |   GET
    p_fail = 1 - (1 - p_loss) ** 2
    workers = [0.0] * concurrency
    heapq.heapify(workers)
    queue = list(range(n_meters)); done = np.zeros(n_meters); exchanges = 0; requeues = 0
    qi = 0
    while qi < len(queue):
        m = queue[qi]; qi += 1
        t = heapq.heappop(workers)
        ok_all = True
        for _ in range(steps):
            for attempt in range(max_tries):
                exchanges += 1
                if rng.random() >= p_fail:
                    t += rtt_s; break
                t += 2 * rtt_s
            else:
                ok_all = False; break
        if ok_all:
            done[m] = t
        else:
            queue.append(m); requeues += 1
        heapq.heappush(workers, t)
    return {"needs_association": needs_assoc, "exchanges_per_meter": steps, "total_exchanges": exchanges, "requeues": requeues,
            "t50_s": round(float(np.percentile(done, 50)), 1), "t95_s": round(float(np.percentile(done, 95)), 1), "t_all_s": round(float(done.max()), 1)}
