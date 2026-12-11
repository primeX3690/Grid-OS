"""Distribution-transformer (DTR) energy-balance audit and theft-node pinpointing.

Per interval:  E_dtr = sum(E_consumer) + E_I2R(line) + E_noload + E_theft   ->   residual = E_dtr - sum(E_consumer) - E_I2R - E_noload.
The technical term is computed from physics (I^2 R with R of the LT network, no-load core loss), so a persistent positive residual is
non-technical loss. Pinpointing: non-negative least squares of the residual series on the consumers' reported-energy series (bypass theft
removes energy in proportion to use), with a prior boost from DLMS tamper scores and an L1-style sparsity cut. Meter measurement
uncertainty sets the alarm threshold, so a noisy-but-honest DTR is not flagged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls


@dataclass(frozen=True)
class DtrSpec:
    name: str
    r_lt_ohm: float = 0.02              # equivalent LT-side resistance (line + winding referred to LV) per phase
    v_ll: float = 415.0
    pf: float = 0.9
    noload_kw: float = 0.5
    meter_err: float = 0.005            # combined class error of the DTR meter + CT
    consumer_err: float = 0.01


def technical_loss_kwh(total_kw: np.ndarray, spec: DtrSpec, dt_h: float) -> np.ndarray:
    """I^2 R + core loss per interval. total_kw is the DTR-side demand; I = P / (sqrt3 V pf); loss = 3 I^2 R."""
    i = np.asarray(total_kw, float) * 1000.0 / (np.sqrt(3.0) * spec.v_ll * spec.pf)
    return (3.0 * i ** 2 * spec.r_lt_ohm / 1000.0 + spec.noload_kw) * dt_h


def audit(dtr_kwh: np.ndarray, consumer_kwh: np.ndarray, spec: DtrSpec, dt_h: float = 0.25, k_sigma: float = 3.0) -> dict:
    """dtr_kwh: (T,), consumer_kwh: (T, N). Returns balance, loss split and whether the DTR is flagged."""
    dtr_kwh = np.asarray(dtr_kwh, float); C = np.asarray(consumer_kwh, float)
    tech = technical_loss_kwh(dtr_kwh / dt_h, spec, dt_h)
    resid = dtr_kwh - C.sum(axis=1) - tech
    sigma = np.sqrt((spec.meter_err * dtr_kwh) ** 2 + (spec.consumer_err ** 2) * (C ** 2).sum(axis=1))
    mean_r, mean_s = resid.mean(), np.sqrt((sigma ** 2).mean() / max(len(resid), 1))
    flagged = bool(mean_r > k_sigma * mean_s and mean_r > 0.01 * dtr_kwh.mean())
    return {"residual_kwh": resid, "technical_kwh": float(tech.sum()), "input_kwh": float(dtr_kwh.sum()), "billed_kwh": float(C.sum()),
            "nontechnical_kwh": float(max(resid.sum(), 0.0)), "nontechnical_pct": float(100.0 * max(resid.sum(), 0.0) / max(dtr_kwh.sum(), 1e-9)),
            "technical_pct": float(100.0 * tech.sum() / max(dtr_kwh.sum(), 1e-9)), "flagged": flagged, "threshold_kwh_per_interval": float(k_sigma * mean_s)}


def pinpoint(resid_kwh: np.ndarray, consumer_kwh: np.ndarray, tamper_scores: np.ndarray | None = None, top_k: int = 5, min_share: float = 0.05) -> list[dict]:
    """Rank consumers by the share of the residual they explain. tamper_scores (N,) raises the prior of tampered meters."""
    C = np.asarray(consumer_kwh, float)
    scale = C.mean(axis=0) + 1e-9
    A = C / scale                                    # unit-mean columns so NNLS is not dominated by big consumers
    x, _ = nnls(A, np.asarray(resid_kwh, float), maxiter=50 * A.shape[1])
    missing = x * scale * 0 + x * C.mean(axis=0) / 1.0          # kWh/interval attributed to each consumer
    tot = missing.sum()
    ts = np.zeros(C.shape[1]) if tamper_scores is None else np.asarray(tamper_scores, float)
    conf = missing / max(tot, 1e-9)
    rank = np.argsort(-(conf + 0.15 * ts / (1.0 + ts.max() if ts.max() > 0 else 1.0)))
    return [{"consumer": int(i), "missing_kwh_per_interval": float(missing[i]), "share": float(conf[i]), "tamper_score": float(ts[i])}
            for i in rank[:top_k] if conf[i] >= min_share or ts[i] > 0]


def consumption_anomaly(kwh: np.ndarray, peers_kwh: np.ndarray | None = None) -> np.ndarray:
    """Per-consumer anomaly 0..1 from (a) step drop (CUSUM on log-level), (b) share of near-zero intervals while peers consume, (c) deviation from peers."""
    X = np.asarray(kwh, float)
    T, N = X.shape
    peer = np.median(X, axis=1, keepdims=True) if peers_kwh is None else np.asarray(peers_kwh, float).reshape(T, -1).mean(axis=1, keepdims=True)
    score = np.zeros(N)
    lv = np.log1p(X * 100.0)
    for n in range(N):
        base = lv[: T // 2, n].mean(); sd = lv[: T // 2, n].std() + 1e-6
        late = lv[T // 2:, n].mean()
        step = max(0.0, (base - late) / (3.0 * sd + 0.3))
        zeros = float(np.mean((X[:, n] < 0.05 * peer[:, 0]) & (peer[:, 0] > 0.05 * peer.mean())))
        ratio = float(max(0.0, 1.0 - X[:, n].sum() / max(peer.sum(), 1e-9)))
        score[n] = min(1.0, 0.5 * min(step, 1.0) + 0.3 * zeros + 0.2 * ratio)
    return score
