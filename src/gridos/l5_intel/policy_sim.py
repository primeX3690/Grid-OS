"""Layer 5 — strategic expansion and policy simulation (the "digital sandbox" for ministries).

``simulate_solar_expansion`` answers: *if N new solar plants are added, what happens to the grid and where must the
transmission be upgraded?*  On a bus-level case it

1. fixes thermal ratings from the **base** case at the hour of peak load (``margin`` x base flow, or the case's own
   ratings when ``use_case_ratings``),
2. adds the plants as negative load at the chosen buses (default: one plant at each of the N largest-load buses,
   i.e. siting "load"; "spread" takes every k-th bus; or pass explicit buses),
3. runs an AC power flow for each hour of a day (load shape x solar shape),
4. reports per-hour max loading, voltage range, losses, slack output, the branches that exceed their rating, and an
   upgrade list (extra MVA needed, hours overloaded).

The slack bus absorbs the balance (conventional units are displaced); unit commitment is not re-optimised here.  Load
and solar shapes are simple synthetic curves unless the caller passes measured ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridos.l1_twin.powerflow import (B_I, B_TYPE, F_BUS, G_BUS, G_STATUS, PD, PG, RATE_A, REF, T_BUS, Network, PowerFlowError,
                                      ac_power_flow)

DAY_LOAD = np.array([0.62, 0.58, 0.56, 0.55, 0.57, 0.64, 0.74, 0.84, 0.90, 0.93, 0.95, 0.96, 0.95, 0.94, 0.93, 0.93,
                     0.95, 0.99, 1.00, 0.97, 0.90, 0.81, 0.72, 0.66])


def solar_shape(hours=np.arange(24), doy: int = 120, lat_deg: float = 26.0) -> np.ndarray:
    """Per-unit plant output over the day from the Haurwitz clear-sky model at the given day-of-year and latitude (normalised to 1000 W/m2),
    with a 0.86 system derate and clipping at 1.0 (DC/AC ratio).  Default: 30 April, 26 N."""
    from .forecast_ext import clear_sky_ghi
    g = clear_sky_ghi(np.asarray(hours), lat_deg, start_doy=doy)
    return np.clip(0.86 * g / 1000.0 * 1.15, 0.0, 1.0)


@dataclass
class HourResult:
    hour: int
    converged: bool
    max_loading_pct: float
    min_vm: float
    max_vm: float
    loss_mw: float
    slack_mw: float
    overloaded: list


@dataclass
class UpgradeNeed:
    branch: int
    from_bus: int
    to_bus: int
    rating_mva: float
    peak_mva: float
    extra_mva: float
    hours_overloaded: int


@dataclass
class PolicyResult:
    plants: list                                   # (bus_id, mw)
    siting: str
    base: list
    scenario: list
    upgrades: list
    total_solar_mw: float
    peak_solar_hour: int

    @property
    def n_overloaded_branches(self) -> int:
        return len(self.upgrades)

    @property
    def reverse_slack_hours(self) -> list:
        return [h.hour for h in self.scenario if h.slack_mw < 0]


def _pick_buses(net: Network, n: int, siting: str, buses: list | None) -> list[int]:
    ids = net.bus[:, B_I].astype(int)
    if buses is not None:
        return [int(b) for b in buses]
    cand = [i for i in range(net.n) if net.bus[i, B_TYPE] != REF]
    if siting == "load":
        cand = sorted(cand, key=lambda i: -net.bus[i, PD])
    elif siting == "spread":
        step = max(1, len(cand) // max(n, 1))
        cand = cand[::step]
    else:
        raise ValueError("siting must be 'load' or 'spread' (or pass buses=)")
    return [int(ids[i]) for i in (cand * (n // max(len(cand), 1) + 1))[:n]]


def hour_network(net: Network, k_load: float, plants: list, solar_h: float) -> Network:
    """Load scaled by ``k_load``; solar as negative load; conventional (non-slack) units follow net load proportionally,
    so the slack only covers losses and imbalance (otherwise a low-load hour would just dump power into the slack)."""
    ids = {int(b): i for i, b in enumerate(net.bus[:, B_I])}
    n = net.scale_load(k_load)
    s_tot = 0.0
    for bus, mw in plants:
        n.bus[ids[bus], PD] -= mw * solar_h
        s_tot += mw * solar_h
    pd0 = float(net.bus[:, PD].sum())
    f = max(float(n.bus[:, PD].sum()), 0.0) / pd0 if pd0 > 0 else 1.0
    ref_bus = {int(net.bus[i, B_I]) for i in range(net.n) if net.bus[i, B_TYPE] == REF}
    for g in n.gen:
        if g[G_STATUS] > 0 and int(g[G_BUS]) not in ref_bus:
            g[PG] *= f
    return n


def _run_day(net: Network, plants: list, load_shape, solar, rate_a: np.ndarray, hours=range(24)) -> list[HourResult]:
    out, v0 = [], None
    for h in hours:
        n = hour_network(net, float(load_shape[h]), plants, float(solar[h]))
        try:
            r = ac_power_flow(n, v0=v0)
        except PowerFlowError:
            out.append(HourResult(h, False, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), []))
            continue
        v0 = r.v
        smax = np.maximum(np.hypot(r.p_from, r.q_from), np.hypot(r.p_to, r.q_to))
        load_pct = 100.0 * smax / rate_a
        over = [(int(k), float(smax[k])) for k in np.where(load_pct > 100.0 + 1e-9)[0]]
        out.append(HourResult(h, True, float(load_pct.max()), r.min_vm, float(r.vm.max()), r.loss_mw, r.slack_p_mw, over))
    return out


def simulate_solar_expansion(net: Network, n_plants: int = 50, mw_each: float = 20.0, siting: str = "load",
                             buses: list | None = None, margin: float = 1.25, use_case_ratings: bool = False,
                             load_shape=DAY_LOAD, solar=None, headroom: float = 0.10) -> PolicyResult:
    solar = solar_shape() if solar is None else solar
    peak_h = int(np.argmax(load_shape))
    base_net = hour_network(net, float(load_shape[peak_h]), [], 0.0)
    if use_case_ratings:
        rate = net.branch[:, RATE_A].copy()
    else:
        rated = base_net.with_derived_ratings(margin)
        rate = rated.branch[:, RATE_A].copy()
    sel = _pick_buses(net, n_plants, siting, buses)
    plants = [(b, mw_each) for b in sel]
    base = _run_day(net, [], load_shape, solar, rate)
    scen = _run_day(net, plants, load_shape, solar, rate)
    need: dict[int, list] = {}
    for hr in scen:
        for k, s in hr.overloaded:
            need.setdefault(k, []).append(s)
    ups = []
    for k, vals in sorted(need.items(), key=lambda kv: -max(kv[1]) / rate[kv[0]]):
        pk = max(vals)
        ups.append(UpgradeNeed(k, int(net.branch[k, F_BUS]), int(net.branch[k, T_BUS]), float(rate[k]), float(pk),
                               float(pk * (1 + headroom) - rate[k]), len(vals)))
    return PolicyResult(plants, siting, base, scen, ups, n_plants * mw_each, int(np.argmax(solar)))
