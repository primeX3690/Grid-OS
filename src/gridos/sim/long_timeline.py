"""Multi-year timeline on the 39-bus New England units and an out-of-sample validation of the cascade-risk score.

v0.7 fitted `risk = logistic(k (utilisation - u0))` to the user's 7-row timeline: two parameters, seven points — a calibration, not a validation. Here the model is
tested on a long, physics-labelled timeline instead:
  demand      `real_data.year_profile` (published peak anchors, synthetic shape/season/growth) scaled to the 5900 MW system peak, hourly, 3 years by default
  availability each of the 10 units follows a two-state forced-outage Markov chain (FOR x MTTR per kind, see FOR_MTTR); capacity online = sum of units up
  label       physics: after the instantaneous loss of the largest online unit the frequency model (`ne39.frequency_response`, primary reserve = headroom left at that
              dispatch) gives the UFLS shed; risk = shed / 23 % of demand (the three stages together), 1.0 when demand exceeds the online capacity
Validation is blocked in time (fit on years 1..n-1, test on the last year). The labels are model output, not observed cascades: what this validates is that a one-feature
utilisation logistic (and a two-feature one that adds the N-1 reserve) reproduces the frequency-model risk out of sample, and how badly the 7-point calibration
transfers. It does not validate the frequency model itself — that needs real disturbance records (see docs/DATA_V08.md).
"""
from __future__ import annotations

import numpy as np

from gridos.l1_twin import ne39
from gridos.l5_intel.real_data import year_profile

FOR_MTTR = {"coal": (0.08, 60.0), "gas": (0.05, 30.0), "hydro": (0.03, 24.0)}      # forced-outage rate, mean time to repair (h) — assumed typical values, not data
UFLS_MAX = 0.05 + 0.08 + 0.10


def availability(n_hours: int, seed: int = 1) -> np.ndarray:
    """(n_hours, 10) boolean units-up from independent two-state Markov chains with the given FOR and MTTR."""
    rng = np.random.default_rng(seed)
    up = np.ones((n_hours, len(ne39.UNITS)), bool)
    for j, u in enumerate(ne39.UNITS):
        f, mttr = FOR_MTTR[u.kind]
        p_rep = 1.0 / mttr
        p_fail = f * p_rep / (1 - f)
        state = True
        r = rng.random(n_hours)
        for t in range(n_hours):
            state = (r[t] >= p_fail) if state else (r[t] < p_rep)
            up[t, j] = state
    return up


_CACHE: dict = {}


def physics_risk(mask: tuple, demand_mw: float) -> float:
    """UFLS shed fraction / 23 % after losing the largest online unit; 1.0 if the online capacity is below demand. Cached on (mask, 1 % utilisation bin)."""
    units = [u for u, m in zip(ne39.UNITS, mask) if m]
    cap = sum(u.pmax for u in units)
    if cap <= demand_mw:
        return 1.0
    ub = round(demand_mw / cap, 2)
    key = (mask, ub)
    if key not in _CACHE:
        r = ne39.frequency_response(units=units, demand_mw=ub * cap, T=12.0, dt=0.02)
        _CACHE[key] = min(1.0, r["ufls_shed_mw"] / max(ub * cap, 1.0) / UFLS_MAX)
    return _CACHE[key]


def build(years: float = 3.0, seed: int = 1, region: str = "india", peak_mw: float = 5900.0, growth: float = 0.01) -> dict:
    t, y = year_profile(region, years=years, step_min=60, seed=seed, growth=growth)
    y = y / y[: 8760].max()                                   # peak of the first year = 1.0
    demand = peak_mw * y                                      # first-year peak 5900 MW; `growth` per year pushes later years toward the 6200 MW capacity
    up = availability(len(demand), seed + 7)
    pmax = np.array([u.pmax for u in ne39.UNITS])
    cap = (up * pmax).sum(axis=1)
    util = demand / cap
    risk = np.array([physics_risk(tuple(bool(x) for x in up[i]), float(demand[i])) for i in range(len(demand))])
    largest = (up * pmax).max(axis=1)
    reserve_n1 = (cap - demand - largest) / demand            # <0: not N-1 secure
    return {"t_h": t, "demand_mw": demand, "cap_mw": cap, "util": util, "risk": risk, "reserve_n1": reserve_n1, "units_up": up}


def _logistic_fit(u: np.ndarray, y: np.ndarray):
    best = (1e9, 0.0, 0.0)
    for k in np.linspace(5, 80, 76):
        for u0 in np.linspace(0.6, 1.0, 81):
            e = float(np.mean((1 / (1 + np.exp(-k * (u - u0))) - y) ** 2))
            if e < best[0]:
                best = (e, float(k), float(u0))
    return best[1], best[2]


def _auc(score: np.ndarray, ev: np.ndarray) -> float:
    pos, neg = score[ev], score[~ev]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def validate_risk_model(years: float = 3.0, seed: int = 1, event_threshold: float = 0.05, growth: float = 0.01) -> dict:
    """Fit on all but the last year, test on the last. Compares: (a) the 7-point v0.7 calibration transferred as is, (b) 1-feature logistic refit on the long data,
    (c) 2-feature logistic (utilisation and N-1 reserve), (d) constant mean. Metrics: MAE of the score, AUC for the event `risk >= threshold`, Brier on the event."""
    from sklearn.linear_model import LogisticRegression
    from gridos.l1_twin.gridspec_v2 import fit_risk_model, load_area_spec, load_area_timeline
    d = build(years, seed, growth=growth)
    n = len(d["risk"]); cut = int(n * (years - 1) / years) if years > 1 else n // 2
    tr, te = slice(0, cut), slice(cut, n)
    u, y, r1 = d["util"], d["risk"], d["reserve_n1"]
    ev = y >= event_threshold
    seven = fit_risk_model(load_area_spec(), load_area_timeline())
    k7, u07 = seven["k"], seven["u0"]
    k, u0 = _logistic_fit(u[tr], y[tr])
    p_seven = 1 / (1 + np.exp(-k7 * (u[te] - u07)))
    p_one = 1 / (1 + np.exp(-k * (u[te] - u0)))
    X = np.c_[u, np.clip(r1, -0.5, 1.0)]
    clf = LogisticRegression(C=100.0, max_iter=2000).fit(X[tr], ev[tr]) if ev[tr].any() and (~ev[tr]).any() else None
    p_two = clf.predict_proba(X[te])[:, 1] if clf is not None else np.full(te.stop - te.start, np.nan)
    mean = float(y[tr].mean())

    def stats(p_score, p_event, brier=False):
        return {"mae": round(float(np.mean(np.abs(p_score - y[te]))), 4), "auc": round(_auc(p_event, ev[te]), 3),
                "brier": round(float(np.mean((np.clip(p_event, 0, 1) - ev[te]) ** 2)), 4) if brier else None}
    return {"hours": n, "test_hours": int(te.stop - te.start), "event_threshold": event_threshold, "event_rate_train": round(float(ev[tr].mean()), 4),
            "event_rate_test": round(float(ev[te].mean()), 4), "peak_util_test": round(float(u[te].max()), 3), "n_outage_states": len({tuple(r) for r in d["units_up"]}),
            "seven_point_calibration": {"k": k7, "u0": u07, **stats(p_seven, p_seven)},
            "refit_one_feature": {"k": round(k, 1), "u0": round(u0, 3), **stats(p_one, p_one)},
            "two_feature_utilisation_and_n1_reserve": ({"auc": round(_auc(p_two, ev[te]), 3), "brier": round(float(np.mean((p_two - ev[te]) ** 2)), 4), "mae": None} if clf is not None else None),
            "constant_mean": {"mae": round(float(np.mean(np.abs(mean - y[te]))), 4), "auc": 0.5, "brier": None}, "brier_constant_event_rate": round(float(np.mean((ev[tr].mean() - ev[te]) ** 2)), 4)}
