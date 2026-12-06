"""Multi-zone coupled runs and sub-second co-simulation exchange studies."""
from __future__ import annotations

import numpy as np

from gridos.cosim.arq import WindowedChannel
from gridos.cosim.link import ReliableChannel, SimLink
from gridos.l1_twin.powerflow import Network
from gridos.l1_twin.zonegraph import build_multizone


def multizone_trip(case: str = "ieee118", k: int = 4, couple_every_s: float = 0.5, duration_s: float = 20.0, margin: float = 1.6) -> dict:
    """Largest unit of zone Z1 trips at 2 s. Returns per-zone nadirs, tie-vs-network flow agreement and the zone-graph facts."""
    net = Network.from_json(case).with_derived_ratings(margin)
    sim, zg, ag = build_multizone(net, k, couple_every_s=couple_every_s)
    name = list(sim.msys.areas)[1]
    big = max(sim.msys.areas[name].generators, key=lambda g: g.p)
    lost = big.p
    r = sim.run(duration_s, dt=0.02, events=[(2.0, lambda s: s.msys.areas[name].trip_generator(big.name))], agents=ag)
    d = np.abs(r["tie_flows"] - r["pf_boundary_flows"])
    return {"zones": k, "edges": zg.edges, "is_tree": zg.is_tree, "couple_every_s": couple_every_s, "lost_mw": round(float(lost), 1),
            "nadir_hz": {n: round(float(r[f"f:{n}"].min()), 3) for n in sim.msys.areas}, "final_hz": {n: round(float(r[f"f:{n}"][-1]), 3) for n in sim.msys.areas},
            "initial_tie_vs_network_mw": [round(float(x), 2) for x in d[0]], "max_tie_vs_network_mw": [round(float(x), 1) for x in d.max(axis=0)],
            "tie_flows_end_mw": [round(float(x), 1) for x in r["tie_flows"][-1]], "events": r["events"], "result": r}


def exchange_study(step_s: float = 0.1, losses=(0.0, 0.1, 0.3), n: int = 300, rto_s: float | None = None, pipelined: bool = True) -> list[dict]:
    """Exactly-once delivery and deadline hits of the reliable exchange at a given step. Deadline = 0.9 x step."""
    rto = rto_s if rto_s is not None else 0.05           # must exceed the round trip (~45 ms here) or every packet is sent twice
    out = []
    for loss in losses:
        ch = ReliableChannel(SimLink(loss=loss, dup=0.2 * (loss > 0), reorder=0.2 * (loss > 0), corrupt=0.1 * (loss > 0), seed=3), SimLink(loss=loss, seed=4), rto_s=rto, max_tries=10)
        res = [ch.send(k, f"s{k}".encode(), step_s * k, wait_ack=not pipelined) for k in range(n)]
        ch.flush(step_s * n)
        lat = np.array([r.t_delivered - step_s * i for i, r in enumerate(res) if r.delivered])
        out.append({"step_s": step_s, "loss": loss, "pipelined": pipelined, "exactly_once_in_order": bool(ch.stats["exactly_once_in_order"]), "delivered": int(ch.stats["delivered"]), "failed": list(ch.stats["failed"]),
                    "p50_ms": round(float(np.percentile(lat, 50)) * 1e3, 1), "p99_ms": round(float(np.percentile(lat, 99)) * 1e3, 1),
                    "deadline_miss_frac": round(float((lat > 0.9 * step_s).mean()), 3), "retransmissions": int(ch.stats["retransmissions"])})
    return out


def exchange_study_windowed(step_s: float = 0.05, losses=(0.0, 0.1, 0.3), n: int = 400, reorder: float = 0.0, dup: float = 0.0, **kw) -> list[dict]:
    """Same measurement as `exchange_study` for the windowed SACK ARQ (`gosim.cosim.arq`). Deadline = 0.9 x step.
    Default sender: bundle=4, k adaptive copies (<= max_copies) aiming at p^k <= target_miss. `frames_per_step` is the bandwidth price."""
    kw = {"bundle": 4, "max_copies": 6, "target_miss": 0.005, **kw}
    out = []
    for loss in losses:
        ch = WindowedChannel(SimLink(loss=loss, dup=dup, reorder=reorder, seed=3), SimLink(loss=loss, seed=4), **kw)
        for k in range(n):
            ch.send(k, f"s{k}".encode(), step_s * k)
        ch.flush(step_s * n)
        lat = np.array([ch.t_deliv[i] - step_s * i for i in range(n) if i in ch.t_deliv])
        st = ch.stats
        out.append({"step_s": step_s, "loss": loss, "delivered": int(len(lat)), "gaps": len(st["gaps"]), "failed": st["failed"], "exactly_once_in_order": bool(st["exactly_once_in_order"]),
                    "p50_ms": round(float(np.percentile(lat, 50)) * 1e3, 1), "p99_ms": round(float(np.percentile(lat, 99)) * 1e3, 1),
                    "deadline_miss_frac": round(float((lat > 0.9 * step_s).mean()), 3), "frames_per_step": round(st["frames_sent"] / n, 2),
                    "fast_retransmissions": st["fast_retransmissions"], "p_loss_estimate": st["p_loss_estimate"]})
    return out
