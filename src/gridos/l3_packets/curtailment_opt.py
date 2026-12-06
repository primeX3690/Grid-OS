"""Layer 3 - renewable curtailment optimiser with negative prices: where does surplus energy go instead of being thrown away?

For a site (or a congested zone) with available renewable output g_t, a market price p_t (which may be NEGATIVE) and four ways to use energy:
* sell/export up to the connection limit ``export_mw`` (earns p_t: negative p_t means it COSTS to inject)
* charge a battery (power, energy, round-trip efficiency; may discharge later into the market)
* run an electrolyser (min load fraction, kWh per kg H2, value per kg: only meaningful if the hydrogen has an offtaker at that value)
* curtail (free, always allowed)
the LP maximises total revenue  sum_t [ p_t * inj_t * dt + h2_value * kg_t ]  where  inj_t = g_t - curt_t - ch_t - ely_t + dis_t  (>= 0: no grid import in this version).
Everything is linear in this form, so the optimum is exact; the electrolyser minimum-load is relaxed to a continuous variable above 0 (no on/off integer), which is stated in the
result (``relaxations``): with a real minimum stable load the true optimum is slightly lower. ``baseline`` is the do-nothing-clever policy (export when p >= 0, curtail otherwise).
Neighbour-grid diversion is the export term with the neighbour's price; hydrogen value must be supplied (no market price is built in).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Site:
    export_mw: float = 100.0
    bess_mw: float = 0.0
    bess_mwh: float = 0.0
    bess_eta_rt: float = 0.88
    bess_soc0_frac: float = 0.0
    ely_mw: float = 0.0
    ely_kwh_per_kg: float = 52.0
    h2_value_per_kg: float = 0.0


def optimise(site: Site, g_mw: np.ndarray, price: np.ndarray, dt_h: float = 1.0) -> dict:
    T = len(g_mw); eta = np.sqrt(site.bess_eta_rt)
    # vars per t: curt, ch, dis, ely, + soc_1..soc_T
    idx = lambda name, t: {"curt": 0, "ch": 1, "dis": 2, "ely": 3}[name] * T + t
    ns = 4 * T
    nvar = ns + T
    c = np.zeros(nvar)
    kg_per_mwh = 1000.0 / site.ely_kwh_per_kg
    for t in range(T):
        # revenue = p*(g - curt - ch - ely + dis)*dt + h2v*kg_per_mwh*ely*dt   (maximise -> minimise negative)
        c[idx("curt", t)] += price[t] * dt_h
        c[idx("ch", t)] += price[t] * dt_h
        c[idx("ely", t)] += (price[t] - site.h2_value_per_kg * kg_per_mwh) * dt_h
        c[idx("dis", t)] += -price[t] * dt_h
    const = float(np.sum(price * g_mw) * dt_h)
    bounds = [(0, g_mw[t]) for t in range(T)] + [(0, site.bess_mw)] * T + [(0, site.bess_mw)] * T + [(0, site.ely_mw)] * T + [(0, site.bess_mwh)] * T
    Aeq = np.zeros((T, nvar)); beq = np.zeros(T)
    for t in range(T):                                                   # soc_t = soc_{t-1} + eta*ch*dt - dis*dt/eta
        Aeq[t, ns + t] = 1.0
        if t > 0:
            Aeq[t, ns + t - 1] = -1.0
        Aeq[t, idx("ch", t)] = -eta * dt_h; Aeq[t, idx("dis", t)] = dt_h / eta
        beq[t] = site.bess_soc0_frac * site.bess_mwh if t == 0 else 0.0
    A, b = [], []
    for t in range(T):
        row = np.zeros(nvar)                                             # inj_t <= export limit:  g - curt - ch - ely + dis <= export
        row[idx("curt", t)] = -1; row[idx("ch", t)] = -1; row[idx("ely", t)] = -1; row[idx("dis", t)] = 1
        A.append(row); b.append(site.export_mw - g_mw[t])
        row = np.zeros(nvar)                                             # inj_t >= 0
        row[idx("curt", t)] = 1; row[idx("ch", t)] = 1; row[idx("ely", t)] = 1; row[idx("dis", t)] = -1
        A.append(row); b.append(g_mw[t])
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0:
        return {"feasible": False, "message": res.message}
    x = res.x
    curt, ch, dis, ely = (x[i * T:(i + 1) * T] for i in range(4)); soc = x[ns:]
    inj = g_mw - curt - ch - ely + dis
    revenue = float(np.sum(price * inj) * dt_h + site.h2_value_per_kg * kg_per_mwh * np.sum(ely) * dt_h)
    base_inj = np.where(price >= 0, np.minimum(g_mw, site.export_mw), 0.0)
    base_rev = float(np.sum(price * base_inj) * dt_h)
    return {"feasible": True, "inj_mw": inj, "curtail_mw": curt, "charge_mw": ch, "discharge_mw": dis, "electrolyser_mw": ely, "soc_mwh": soc,
            "revenue": revenue, "baseline_revenue": base_rev, "curtailed_mwh": float(curt.sum() * dt_h), "baseline_curtailed_mwh": float((g_mw - base_inj).sum() * dt_h),
            "h2_kg": float(ely.sum() * dt_h * kg_per_mwh), "relaxations": ["electrolyser minimum load not enforced (no integer on/off)", "no grid import / grid charging"]}


def load_day_csv(path: str) -> tuple:
    """Site day for ``optimise``: CSV columns hour,gen_mw,price (price in the currency per MWh you want revenue in; negative allowed). Returns (gen_mw, price, dt_h).
    Rows must be evenly spaced hourly (or finer) steps; non-finite or negative generation is rejected, not repaired."""
    import csv
    g, p, h = [], [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for i, r in enumerate(csv.DictReader(fh), start=2):
            try:
                h.append(float(r["hour"])); g.append(float(r["gen_mw"])); p.append(float(r["price"]))
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path} line {i}: {e}")
    g, p, h = np.array(g), np.array(p), np.array(h)
    if len(g) < 2 or not np.all(np.isfinite(g)) or not np.all(np.isfinite(p)) or (g < 0).any():
        raise ValueError(f"{path}: need >= 2 rows, finite values, gen_mw >= 0")
    dts = np.diff(h)
    if not np.allclose(dts, dts[0]) or dts[0] <= 0:
        raise ValueError(f"{path}: hours must be evenly spaced and increasing")
    return g, p, float(dts[0])
