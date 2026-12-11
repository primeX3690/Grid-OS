"""MENA pack: district-cooling pre-cooling. Chiller COP falls as ambient rises (COP = cop0 - k*(T_amb - 35)), so the same cooling costs more electricity at the 15:00
peak than at night. An LP charges chilled-water / ice thermal storage (TES) when it is cool and cheap and discharges it at the peak, minimising the peak electrical demand
that loads the substation transformer (or a cost). Cooling demand is always met; infeasible plans are reported, not faked."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class District:
    chiller_mw_e: float = 40.0          # electrical capacity
    cop0: float = 5.2                   # COP at 35 C ambient
    cop_slope: float = 0.08             # COP lost per K above 35 C
    cop_min: float = 2.0
    tes_mwh_th: float = 300.0           # thermal storage
    tes_loss_per_h: float = 0.005
    tes_charge_mw_th: float = 80.0
    tes_discharge_mw_th: float = 80.0
    tes0_frac: float = 0.2


def cop(d: District, ambient_c) -> np.ndarray:
    return np.maximum(d.cop0 - d.cop_slope * (np.asarray(ambient_c, float) - 35.0), d.cop_min)


def schedule(d: District, cooling_mw_th: np.ndarray, ambient_c: np.ndarray, price: np.ndarray | None = None, objective: str = "peak", dt_h: float = 1.0) -> dict:
    T = len(cooling_mw_th)
    c = cop(d, ambient_c)
    price = np.ones(T) if price is None else np.asarray(price, float)
    # vars: e_t (chiller electric MW) | ch_t | dis_t | soc_t | z (peak)
    n = 4 * T + 1
    iE, iC, iD, iS, z = 0, T, 2 * T, 3 * T, 4 * T
    cost = np.zeros(n)
    if objective == "peak":
        cost[z] = 1.0
        cost[:T] = 1e-4 * price                       # tie-break toward cheaper energy
    else:
        cost[:T] = price * dt_h
    Aeq, beq = np.zeros((2 * T, n)), np.zeros(2 * T)
    for t in range(T):
        Aeq[t, iE + t] = c[t]; Aeq[t, iD + t] = 1; Aeq[t, iC + t] = -1; beq[t] = cooling_mw_th[t]        # cooling balance
        Aeq[T + t, iS + t] = 1; Aeq[T + t, iC + t] = -dt_h; Aeq[T + t, iD + t] = dt_h
        if t > 0:
            Aeq[T + t, iS + t - 1] = -(1 - d.tes_loss_per_h * dt_h)
        else:
            beq[T + t] = d.tes0_frac * d.tes_mwh_th * (1 - d.tes_loss_per_h * dt_h)
    A = np.zeros((T, n)); b = np.zeros(T)
    for t in range(T):
        A[t, iE + t] = 1; A[t, z] = -1
    bounds = [(0, d.chiller_mw_e)] * T + [(0, d.tes_charge_mw_th)] * T + [(0, d.tes_discharge_mw_th)] * T + [(0, d.tes_mwh_th)] * T + [(0, None)]
    bounds[iS + T - 1] = (d.tes0_frac * d.tes_mwh_th, d.tes_mwh_th)                   # end the day at least where it started
    r = linprog(cost, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if r.status != 0:
        return {"feasible": False, "message": r.message}
    e = r.x[:T]
    nostore = cooling_mw_th / c
    return {"feasible": True, "electric_mw": e, "peak_mw": float(e.max()), "no_storage_peak_mw": float(nostore.max()), "tes_soc_mwh": r.x[iS:iS + T], "energy_mwh_e": float(e.sum() * dt_h),
            "no_storage_energy_mwh_e": float(nostore.sum() * dt_h), "peak_reduction_pct": float(100 * (1 - e.max() / nostore.max()))}
