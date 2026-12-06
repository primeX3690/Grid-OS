"""Layer 5 — macro resource allocation and cross-border power routing strategy (24 h LP).

Regions have an hourly demand, an hourly variable-renewable availability, dispatchable capacity at a marginal cost and
an unserved-energy penalty; interconnectors have a capacity, an efficiency (loss) and a ramp limit.  One LP minimises
dispatch cost + unserved penalty (+ tiny curtailment and flow regularisers) over all regions and hours and returns the *schedule*
of cross-border flows.  Compared with each region running alone it quantifies what trading buys, and the schedule can
be handed to the border gates and the clearing node.

Everything here is data-driven: the caller's numbers decide the outcome; the demo data (``demo_system``) are synthetic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


@dataclass
class MacroRegion:
    name: str
    demand_mw: np.ndarray               # (T,)
    renewable_mw: np.ndarray            # (T,) available
    dispatch_cap_mw: float
    dispatch_cost: float = 60.0         # $/MWh
    unserved_cost: float = 3000.0


@dataclass
class Interconnector:
    a: str
    b: str
    cap_mw: float
    efficiency: float = 0.97
    ramp_mw_h: float = 1e9
    kind: str = "HVDC"
    cap_ba_mw: float | None = None      # capacity b -> a when it differs from a -> b (None = symmetric)


@dataclass
class MacroPlan:
    hours: int
    flows: dict                         # (a, b) -> signed net MW a->b per hour (sending end)
    dispatch: dict
    curtail: dict
    unserved: dict
    cost: float
    cost_isolated: float
    balance_error_mw: float

    @property
    def saving(self) -> float:
        return self.cost_isolated - self.cost


def _solve(regions: list[MacroRegion], links: list[Interconnector]) -> tuple:
    T = len(regions[0].demand_mw)
    R, E = len(regions), len(links)
    idx = {r.name: i for i, r in enumerate(regions)}
    # variables per hour: gen[R], curtail[R], unserved[R], pos[E], neg[E]
    nv_h = 3 * R + 2 * E
    N = nv_h * T
    def v(t, kind, i):
        base = t * nv_h
        return base + {"g": 0, "c": R, "u": 2 * R, "p": 3 * R, "n": 3 * R + E}[kind] + i
    c = np.zeros(N); lb = np.zeros(N); ub = np.zeros(N)
    A_eq = lil_matrix((R * T, N)); b_eq = np.zeros(R * T)
    for t in range(T):
        for i, r in enumerate(regions):
            c[v(t, "g", i)] = r.dispatch_cost
            c[v(t, "c", i)] = 0.02
            c[v(t, "u", i)] = r.unserved_cost
            ub[v(t, "g", i)] = r.dispatch_cap_mw
            ub[v(t, "c", i)] = r.renewable_mw[t]
            ub[v(t, "u", i)] = r.demand_mw[t]
        for k, l in enumerate(links):
            ub[v(t, "p", k)] = l.cap_mw
            ub[v(t, "n", k)] = l.cap_mw if l.cap_ba_mw is None else l.cap_ba_mw
            c[v(t, "p", k)] = c[v(t, "n", k)] = 0.05             # > curtailment cost: no loss-burning circulation
        for i, r in enumerate(regions):
            row = t * R + i
            # gen + renewable - curtail + unserved + inflow*eff - outflow = demand
            A_eq[row, v(t, "g", i)] = 1; A_eq[row, v(t, "c", i)] = -1; A_eq[row, v(t, "u", i)] = 1
            b_eq[row] = r.demand_mw[t] - r.renewable_mw[t]
        for k, l in enumerate(links):
            a, b = idx[l.a], idx[l.b]
            A_eq[t * R + a, v(t, "p", k)] += -1.0                 # a sends pos
            A_eq[t * R + b, v(t, "p", k)] += l.efficiency
            A_eq[t * R + b, v(t, "n", k)] += -1.0                 # b sends neg
            A_eq[t * R + a, v(t, "n", k)] += l.efficiency
    # ramp limits on net flow
    rows, rhs = [], []
    A_ub = lil_matrix((2 * E * (T - 1), N)); b_ub = np.zeros(2 * E * (T - 1)); r_i = 0
    for k, l in enumerate(links):
        if l.ramp_mw_h >= 1e8:
            continue
        for t in range(1, T):
            for sgn in (1, -1):
                A_ub[r_i, v(t, "p", k)] = sgn; A_ub[r_i, v(t, "n", k)] = -sgn
                A_ub[r_i, v(t - 1, "p", k)] = -sgn; A_ub[r_i, v(t - 1, "n", k)] = sgn
                b_ub[r_i] = l.ramp_mw_h; r_i += 1
    res = linprog(c, A_ub=A_ub[:r_i].tocsr() if r_i else None, b_ub=b_ub[:r_i] if r_i else None, A_eq=A_eq.tocsr(), b_eq=b_eq,
                  bounds=list(zip(lb, ub)), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res, v, T, R, E


def plan_macro(regions: list[MacroRegion], links: list[Interconnector]) -> MacroPlan:
    res, v, T, R, E = _solve(regions, links)
    x = res.x
    flows = {(l.a, l.b): np.array([x[v(t, "p", k)] - x[v(t, "n", k)] for t in range(T)]) for k, l in enumerate(links)}
    disp = {r.name: np.array([x[v(t, "g", i)] for t in range(T)]) for i, r in enumerate(regions)}
    cur = {r.name: np.array([x[v(t, "c", i)] for t in range(T)]) for i, r in enumerate(regions)}
    uns = {r.name: np.array([x[v(t, "u", i)] for t in range(T)]) for i, r in enumerate(regions)}
    # isolated benchmark: same LP with no links
    iso, *_ = _solve(regions, [])
    bal = 0.0
    idx = {r.name: i for i, r in enumerate(regions)}
    for i, r in enumerate(regions):
        inflow = np.zeros(T)
        for l in links:
            f = flows[(l.a, l.b)]
            if l.b == r.name:
                inflow += np.where(f > 0, f * l.efficiency, f)
            if l.a == r.name:
                inflow += np.where(f < 0, -f * l.efficiency, -f)
        lhs = disp[r.name] + r.renewable_mw - cur[r.name] + uns[r.name] + inflow
        bal = max(bal, float(np.max(np.abs(lhs - r.demand_mw))))
    # cost reporting excludes the artificial regularisers
    def real_cost(d, u):
        return sum(float(np.sum(d[r.name]) * r.dispatch_cost + np.sum(u[r.name]) * r.unserved_cost) for r in regions)
    res_iso, v0, *_ = _solve(regions, [])
    x0 = res_iso.x
    d0 = {r.name: np.array([x0[v0(t, "g", i)] for t in range(T)]) for i, r in enumerate(regions)}
    u0 = {r.name: np.array([x0[v0(t, "u", i)] for t in range(T)]) for i, r in enumerate(regions)}
    return MacroPlan(T, flows, disp, cur, uns, real_cost(disp, uns), real_cost(d0, u0), bal)


def demo_system(hours: int = 24, seed: int = 0) -> tuple[list[MacroRegion], list[Interconnector]]:
    """SYNTHETIC: a solar-rich exporter, a hydro/evening-peak neighbour and a deficit neighbour (not real utility data)."""
    h = np.arange(hours) % 24
    sun = np.where((h > 6) & (h < 18), np.sin(np.pi * (h - 6) / 12.0), 0.0)
    A = MacroRegion("A", 900 + 250 * np.exp(-0.5 * ((h - 20) / 2.5) ** 2), 1800 * sun, 1100, 55.0)
    B = MacroRegion("B", 240 + 260 * np.exp(-0.5 * ((h - 19) / 2.0) ** 2), np.full(hours, 120.0), 220, 80.0)
    C = MacroRegion("C", 620 + 220 * np.exp(-0.5 * ((h - 21) / 2.5) ** 2), 150 * sun, 560, 95.0)
    return [A, B, C], [Interconnector("A", B.name, 450, 0.975, 200.0), Interconnector("A", C.name, 350, 0.97, 150.0)]


# --------------------------------------------------------------------------------------------------------------------
# A South Asian cross-border system anchored on published figures (retrieved 2026-11).  What is sourced and what is assumed:
#   SOURCED   India national peak 260.45 GW (Grid-India, 19 May 2026); Nepal installed ~4.0-4.3 GW, national peak ~2.4-2.9 GW with
#             ~0.7 GW exported at the 1 Jul 2025 system peak, dry-season generation falls sharply and Nepal imports; India-Nepal 400 kV
#             lines allow export up to 1,650 MW and import up to 1,400 MW; Nepal -> Bangladesh 40-60 MW wheeled through India;
#             Bangladesh peak ~18,000 MW in the summer/irrigation season and ~9,500-11,500 MW in winter, imports up to 2,560 MW from
#             India (Baharampur-Bheramara HVDC 1,000 MW + Tripura-Comilla + Adani), ~1.3 GW grid-connected renewables.
#   ASSUMED   hourly shapes (the project's regional profiles), marginal costs ($/MWh), Nepal run-of-river availability by season, India
#             solar availability, corridor efficiencies.  Replace them with operator data; the LP does not care.
# --------------------------------------------------------------------------------------------------------------------
def south_asia_system(season: str = "monsoon", hours: int = 24) -> tuple[list[MacroRegion], list[Interconnector]]:
    from .regions import REGIONS
    if season not in ("monsoon", "winter"):
        raise ValueError("season must be 'monsoon' or 'winter'")
    h = np.arange(hours) % 24
    sun = np.where((h > 6) & (h < 18), np.sin(np.pi * (h - 6) / 12.0), 0.0)

    def shape(code: str) -> np.ndarray:
        prof = REGIONS[code]
        s_ = np.zeros(24)
        hod = np.arange(24)
        for h0, w, a in prof.daily_peaks:
            d = np.minimum(np.abs(hod - h0), 24 - np.abs(hod - h0))
            s_ += a * np.exp(-0.5 * (d / w) ** 2)
        s_ = prof.min_ratio + (1 - prof.min_ratio) * s_ / s_.max()
        return (s_ / s_.max())[h]
    mon = season == "monsoon"
    india = MacroRegion("IN", 260_450.0 * (0.93 if mon else 0.94) * shape("IN"), 100_000.0 * sun, 330_000.0, 45.0)
    nepal = MacroRegion("NP", (2_900.0 if mon else 2_150.0) * shape("NP"), np.full(hours, 3_300.0 if mon else 1_050.0), 700.0, 75.0)
    bd_peak = 18_000.0 if mon else 10_500.0
    bd = MacroRegion("BD", bd_peak * shape("IN"), 1_300.0 * sun, 14_500.0, 95.0)       # fuel-limited dispatch ~14.5 GW (BPDB supply on a peak day)
    links = [Interconnector("IN", "NP", 1_400.0, 0.985, 400.0, "AC 400 kV Dhalkebar-Muzaffarpur/Sitamarhi", cap_ba_mw=1_650.0),
             Interconnector("IN", "BD", 2_560.0, 0.975, 600.0, "Bheramara HVDC + Tripura + Adani", cap_ba_mw=0.0),
             Interconnector("NP", "BD", 60.0, 0.96, 1e9, "wheeled via India", cap_ba_mw=0.0)]
    return [india, nepal, bd], links
