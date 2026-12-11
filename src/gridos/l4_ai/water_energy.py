"""Layer 4 - water-energy nexus: schedule a seawater reverse-osmosis (SWRO) desalination plant against the grid.

A plant with a product-water reservoir does not have to run flat out at the same speed all day. This LP chooses the hourly production q_t (m3/h) to minimise the energy cost (or the
peak grid draw) subject to what is physically true of such a plant:
* mass balance: V_{t+1} = V_t + q_t*dt - d_t*dt (reservoir, no losses), V_min <= V <= V_max, end volume >= start volume (a cyclic day)
* plant limits q_min <= q_t <= q_max (membrane trains cannot turn down to zero: ``q_min_frac``), ramp limit per hour (``ramp_frac``)
* energy intensity e_kwh_m3 (SWRO ~ 3-4 kWh/m3 at the plant, a parameter) so grid power P_t = e*q_t, with an optional hard cap per hour ``cap_mw[t]`` (evening AC peak)
* water demand d_t is always met: if the cap and the reservoir make that impossible the result says ``feasible = False`` instead of returning a plan that runs dry.
The saving comes only from the reservoir (hours of storage) and the allowed turn-down; with a small reservoir the LP correctly returns almost the flat schedule.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class Plant:
    q_max_m3h: float = 20000.0
    q_min_frac: float = 0.6
    ramp_frac: float = 0.2          # of q_max per hour
    e_kwh_m3: float = 3.5
    v_max_m3: float = 240000.0      # ~12 h at q_max
    v_min_m3: float = 24000.0
    v0_m3: float = 120000.0


def schedule(pl: Plant, demand_m3h: np.ndarray, price: np.ndarray | None = None, cap_mw: np.ndarray | None = None, objective: str = "cost", dt_h: float = 1.0) -> dict:
    T = len(demand_m3h)
    price = np.ones(T) if price is None else np.asarray(price, float)
    # variables: q_0..q_{T-1}, V_1..V_T, (peak) z
    nq, nv = T, T
    nvar = nq + nv + (1 if objective == "peak" else 0)
    c = np.zeros(nvar)
    if objective == "cost":
        c[:nq] = pl.e_kwh_m3 * price * dt_h / 1000.0           # MWh-equivalent cost units
    elif objective == "peak":
        c[-1] = 1.0
    else:
        raise ValueError(objective)
    Aeq = np.zeros((T, nvar)); beq = np.zeros(T)
    for t in range(T):                                          # V_{t+1} - V_t - q_t dt = -d_t dt
        Aeq[t, nq + t] = 1.0
        if t > 0:
            Aeq[t, nq + t - 1] = -1.0
        Aeq[t, t] = -dt_h
        beq[t] = -demand_m3h[t] * dt_h + (pl.v0_m3 if t == 0 else 0.0)
    bounds = [(pl.q_min_frac * pl.q_max_m3h, pl.q_max_m3h)] * nq + [(pl.v_min_m3, pl.v_max_m3)] * nv
    if objective == "peak":
        bounds.append((0, None))
    A, b = [], []
    # end volume >= start volume
    row = np.zeros(nvar); row[nq + T - 1] = -1.0; A.append(row); b.append(-pl.v0_m3)
    # ramps
    for t in range(1, T):
        for sgn in (1, -1):
            row = np.zeros(nvar); row[t] = sgn; row[t - 1] = -sgn; A.append(row); b.append(pl.ramp_frac * pl.q_max_m3h * dt_h)
    if cap_mw is not None:
        for t in range(T):
            row = np.zeros(nvar); row[t] = pl.e_kwh_m3 / 1000.0; A.append(row); b.append(float(cap_mw[t]))
    if objective == "peak":
        for t in range(T):
            row = np.zeros(nvar); row[t] = pl.e_kwh_m3 / 1000.0; row[-1] = -1.0; A.append(row); b.append(0.0)
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0:
        return {"feasible": False, "message": res.message}
    q = res.x[:nq]; V = np.concatenate([[pl.v0_m3], res.x[nq:nq + nv]])
    p_mw = q * pl.e_kwh_m3 / 1000.0
    flat = np.full(T, float(np.mean(demand_m3h)))                 # the flat plan that produces exactly the daily demand
    flat = np.clip(flat, pl.q_min_frac * pl.q_max_m3h, pl.q_max_m3h)
    return {"feasible": True, "q_m3h": q, "volume_m3": V, "power_mw": p_mw, "peak_mw": float(p_mw.max()), "cost": float(np.sum(p_mw * price * dt_h)),
            "flat_peak_mw": float(np.max(flat * pl.e_kwh_m3 / 1000.0)), "flat_cost": float(np.sum(flat * pl.e_kwh_m3 / 1000.0 * price * dt_h)),
            "water_served_m3": float(np.sum(demand_m3h) * dt_h)}


def ro_solar_shift(pl: Plant, demand_m3h: np.ndarray, solar_mw: np.ndarray, grid_price: np.ndarray | None = None, solar_value: float = 0.1) -> dict:
    """MENA pack: shift SWRO production into the solar-surplus hours. Price signal = grid price minus a bonus proportional to available solar, then ``schedule``.
    Returns the plan and the share of plant energy drawn in hours where solar >= 50 % of its peak, versus the flat plan."""
    T = len(demand_m3h)
    base = np.ones(T) if grid_price is None else np.asarray(grid_price, float)
    sig = base - solar_value * np.asarray(solar_mw, float) / max(float(np.max(solar_mw)), 1e-9) * float(np.max(base))
    r = schedule(pl, demand_m3h, sig)
    if not r.get("feasible"):
        return r
    sun = np.asarray(solar_mw) >= 0.5 * np.max(solar_mw)
    e = r["power_mw"]
    flat = np.clip(np.full(T, float(np.mean(demand_m3h))), pl.q_min_frac * pl.q_max_m3h, pl.q_max_m3h) * pl.e_kwh_m3 / 1000.0
    r["solar_hours_share"] = float(e[sun].sum() / e.sum())
    r["flat_solar_hours_share"] = float(flat[sun].sum() / flat.sum())
    return r
