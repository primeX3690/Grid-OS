"""Loss and theft detection (design note: stop theft, cut losses; India / Nepal / Bangladesh use case).

Method: energy balance per transformer/feeder. For each interval, feeder_in - sum(consumer meters) - technical_loss(I^2 R model) = residual.
A persistent residual that exceeds what meter error and the loss model explain points at non-technical loss on THAT transformer
(CUSUM on the standardised residual). Within a flagged transformer, consumers are ranked by how far their profile departs from the
transformer's own other consumers (z-score of the mean-to-peak ratio and a sudden level drop). Output is a ranked inspection list, not an
accusation. Evaluated on synthetic networks with injected theft (hooking, meter bypass, partial bypass): precision/recall are about the
method on that synthetic data, not about any utility.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Network:
    n_tx: int = 40
    consumers_per_tx: int = 30
    hours: int = 24 * 30
    meter_err: float = 0.01          # relative std of each meter
    tech_loss_frac: float = 0.04
    seed: int = 0


def synth(net: Network, theft_tx: set[int] | None = None, theft_frac: float = 0.35, n_thieves: int = 3, mode: str = "bypass"):
    """-> dict(in_kwh[tx,h], meters[tx,c,h], truth set of (tx, c)). Consumption has a daily shape and per-consumer scale."""
    rng = np.random.default_rng(net.seed)
    t = np.arange(net.hours)
    shape = 1.0 + 0.5 * np.sin(2 * np.pi * (t % 24 - 8) / 24) + 0.25 * np.sin(4 * np.pi * (t % 24 - 6) / 24)
    scale = rng.lognormal(0.0, 0.5, size=(net.n_tx, net.consumers_per_tx))
    true = scale[:, :, None] * shape[None, None, :] * (1 + rng.normal(0, 0.1, size=(net.n_tx, net.consumers_per_tx, net.hours)))
    true = np.maximum(true, 0.01)
    truth = set(); meters = true.copy()
    for tx in (theft_tx or set()):
        for c in rng.choice(net.consumers_per_tx, n_thieves, replace=False):
            truth.add((tx, int(c)))
            if mode == "bypass":
                meters[tx, c] = true[tx, c] * (1 - theft_frac)
            elif mode == "night":
                meters[tx, c] = np.where((t % 24 >= 18) | (t % 24 <= 5), true[tx, c] * (1 - theft_frac * 2), true[tx, c])
    tech = net.tech_loss_frac * true.sum(axis=1) * (1 + 0.5 * true.sum(axis=1) / true.sum(axis=1).mean(axis=1, keepdims=True))
    feeder_in = (true.sum(axis=1) + tech) * (1 + rng.normal(0, net.meter_err / 3, size=(net.n_tx, net.hours)))
    meters = meters * (1 + rng.normal(0, net.meter_err, size=meters.shape))
    return {"in": feeder_in, "meters": meters, "truth": truth, "net": net}


def technical_loss(sum_consumption: np.ndarray, frac: float) -> np.ndarray:
    """I^2 R-shaped loss: proportional to the square of the load relative to its own mean (so the fraction rises with load)."""
    m = sum_consumption.mean(axis=-1, keepdims=True)
    return frac * sum_consumption * (1 + 0.5 * sum_consumption / m)


def detect_transformers(d: dict, k_sigma: float = 4.0, assumed_loss_frac: float | None = None) -> dict:
    """``assumed_loss_frac`` is the technical-loss fraction the DETECTOR believes (default: the generator's, i.e. an optimistic test; pass a wrong value
    to see model mismatch: the fleet-median normalisation absorbs a common error)."""
    inn, mt = d["in"], d["meters"]; net = d["net"]
    summed = mt.sum(axis=1)
    resid = inn - summed - technical_loss(summed, net.tech_loss_frac if assumed_loss_frac is None else assumed_loss_frac)
    rel = resid / np.maximum(inn, 1e-9)
    # fleet baseline: the median relative residual across transformers at each hour (cancels common model error), MAD scale
    med = np.median(rel, axis=0)
    dev = rel - med
    mad = np.median(np.abs(dev - np.median(dev))) * 1.4826 + 1e-9
    z = dev / mad
    # CUSUM per transformer
    s = np.zeros(inn.shape[0]); flag = np.zeros(inn.shape[0], bool); first = np.full(inn.shape[0], -1)
    for h in range(inn.shape[1]):
        s = np.maximum(0.0, s + z[:, h] - 1.0)
        new = (s > k_sigma * 4) & ~flag
        first[new] = h; flag |= new
    return {"flagged": set(int(i) for i in np.where(flag)[0]), "first_hour": first, "mean_rel_residual": rel.mean(axis=1)}


def rank_consumers(d: dict, tx: int) -> list[tuple[int, float]]:
    """Consumers of one transformer ordered by suspicion (higher = look first)."""
    m = d["meters"][tx]                                   # c x h
    shape = np.median(m / m.mean(axis=1, keepdims=True), axis=0)
    # compare each consumer with the shape of the others (leave-one-out median shape would be cleaner; the median is robust enough)
    ratio = m / np.maximum(m.mean(axis=1, keepdims=True), 1e-9)
    shape_dev = np.sqrt(((ratio - shape) ** 2).mean(axis=1))
    # level: consumption relative to the transformer's typical consumer, in robust sigmas (a low outlier is suspicious)
    lvl = np.log(m.mean(axis=1))
    lz = (np.median(lvl) - lvl) / (np.median(np.abs(lvl - np.median(lvl))) * 1.4826 + 1e-9)
    # night/evening vs day split
    h = np.arange(m.shape[1]) % 24
    night = m[:, (h >= 18) | (h <= 5)].mean(axis=1) / np.maximum(m[:, (h > 5) & (h < 18)].mean(axis=1), 1e-9)
    nz = (np.median(night) - night) / (np.median(np.abs(night - np.median(night))) * 1.4826 + 1e-9)
    score = np.maximum(lz, 0) * 0.5 + shape_dev / (shape_dev.std() + 1e-9) * 0.5 + np.maximum(nz, 0) * 0.5
    order = np.argsort(-score)
    return [(int(i), float(score[i])) for i in order]


def evaluate(net: Network | None = None, theft_tx: set | None = None, mode: str = "bypass", theft_frac: float = 0.35, top_k: int = 5, assumed_loss_frac: float | None = None) -> dict:
    net = net or Network()
    theft_tx = theft_tx if theft_tx is not None else set(range(0, net.n_tx, 8))
    d = synth(net, theft_tx, theft_frac, 3, mode)
    det = detect_transformers(d, assumed_loss_frac=assumed_loss_frac)
    tp = len(det["flagged"] & theft_tx); fp = len(det["flagged"] - theft_tx); fn = len(theft_tx - det["flagged"])
    hit = tot = 0
    for tx in det["flagged"] & theft_tx:
        top = {c for c, _ in rank_consumers(d, tx)[:top_k]}
        for (t, c) in d["truth"]:
            if t == tx:
                tot += 1; hit += c in top
    return {"transformers": net.n_tx, "theft_transformers": len(theft_tx), "tp": tp, "fp": fp, "fn": fn,
            "transformer_precision": tp / max(tp + fp, 1), "transformer_recall": tp / max(tp + fn, 1),
            f"thieves_in_top{top_k}": hit, "thieves_total_in_found_tx": tot}
