"""Cellular energy routing with physics-constrained interconnector control (V4 layer 3).

* **Cell partitioning**: the network is cut into generation-bearing cells (`l1_twin.powerflow.partition_zones`: electrical-distance seeds); tie branches are the lines whose ends
  lie in different cells. Each cell reports its net position (generation − load).
* **Interconnectors**: HVDC links are *controllable* (a MW set-point within capacity and contract); HVAC ties are *physics* (their flow follows the angles, it cannot be ordered):
  asking to schedule an HVAC tie is an error, and an HVAC overload is a constraint the HVDC schedule must respect, not a quantity the router may set.
* **Energy-router contracts**: bilateral, time-windowed MW caps (firm or interruptible) with a price; the schedule never exceeds the contract valid at that time.
* **Schedule**: linear programme over the HVDC set-points that maximises the price-weighted transfer (value of moving energy from cheap to expensive cells, net of converter losses)
  subject to contract caps and to the thermal limit of EVERY live AC branch using DC power-transfer-distribution factors. The answer is then re-checked with the full AC power flow
  (`ac_check`): DC is the planning model, AC is the referee; the result reports both.
Reactive-power regulation at cell level uses `l4_ai.reactive` (volt/VAR set-points); this module does the active-power side.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from gridos.l1_twin.powerflow import BR_STATUS, BR_X, F_BUS, G_BUS, G_STATUS, PD, PG, PMAX, TAP, T_BUS, Network, PowerFlowError, ac_power_flow, _idx, dc_power_flow, partition_zones


@dataclass
class Cell:
    id: int
    buses: list[int]
    gen_mw: float
    load_mw: float
    gen_cap_mw: float
    ties: list[int] = field(default_factory=list)       # branch indices to other cells

    @property
    def net_mw(self) -> float:
        return self.gen_mw - self.load_mw


def partition_cells(net: Network, k: int) -> list[Cell]:
    ix = _idx(net)
    zones = partition_zones(net, k)
    cell_of = {b: z for z, bs in enumerate(zones) for b in bs}
    cells = []
    for z, bs in enumerate(zones):
        gens = [g for g in net.gen if g[G_STATUS] > 0 and ix[int(g[G_BUS])] in set(bs)]
        cells.append(Cell(z, [int(b) for b in bs], float(sum(g[PG] for g in gens)), float(sum(net.bus[b, PD] for b in bs)), float(sum(min(g[PMAX], 1e4) for g in gens))))
    for j, br in enumerate(net.branch):
        if br[BR_STATUS] > 0:
            a, b = cell_of[ix[int(br[F_BUS])]], cell_of[ix[int(br[T_BUS])]]
            if a != b:
                cells[a].ties.append(j); cells[b].ties.append(j)
    return cells


@dataclass(frozen=True)
class Contract:
    id: str
    cell_from: int
    cell_to: int
    max_mw: float
    start: float
    end: float
    firm: bool = True
    price_eur_per_mwh: float = 0.0


@dataclass(frozen=True)
class Interconnector:
    id: str
    kind: str                       # HVDC | HVAC
    from_bus: int                   # positional bus index
    to_bus: int
    cap_mw: float
    loss_frac: float = 0.015
    ramp_mw_per_s: float = 50.0
    branch: int | None = None       # HVAC: index of the AC branch
    contract: str | None = None


@dataclass
class Schedule:
    feasible: bool
    setpoints_mw: dict[str, float]
    objective_eur_per_h: float
    max_dc_loading: float                    # fraction of the most loaded branch's limit (DC model)
    binding: list[int]
    reason: str = ""
    ac: dict | None = None


def _dc_matrices(net: Network):
    ix = _idx(net); n = net.n
    f = np.array([ix[int(b)] for b in net.branch[:, F_BUS]]); t = np.array([ix[int(b)] for b in net.branch[:, T_BUS]])
    live = net.branch[:, BR_STATUS] > 0
    tap = np.where(net.branch[:, TAP] == 0, 1.0, net.branch[:, TAP])
    b = np.where(live, 1.0 / (net.branch[:, BR_X] * tap), 0.0)
    B = np.zeros((n, n))
    np.add.at(B, (f, f), b); np.add.at(B, (t, t), b); np.add.at(B, (f, t), -b); np.add.at(B, (t, f), -b)
    ref = int(np.where(net.bus[:, 1] == 3)[0][0])
    idx = [i for i in range(n) if i != ref]
    X = np.zeros((n, n))
    X[np.ix_(idx, idx)] = np.linalg.inv(B[np.ix_(idx, idx)])
    return f, t, b, X, live


def ptdf_injection(net: Network, bus_from: int, bus_to: int, loss_frac: float = 0.0) -> np.ndarray:
    """Branch-flow change (MW per MW of HVDC transfer) when a link takes 1 MW at `bus_from` and delivers (1 - loss) MW at `bus_to` (balanced at the slack)."""
    f, t, b, X, live = _dc_matrices(net)
    e = np.zeros(net.n); e[bus_to] += 1.0 - loss_frac; e[bus_from] -= 1.0
    theta = X @ e                                                    # per-unit angle change for 1 per-unit injection pattern
    return b * (theta[f] - theta[t]) * live


def schedule_hvdc(net: Network, links: list[Interconnector], limits_mw: np.ndarray, price_eur_per_mwh: dict[int, float], contracts: dict[str, Contract] | None = None,
                  t: float = 0.0, ac_verify: bool = True, max_refine: int = 4) -> Schedule:
    """Choose HVDC set-points (MW, + = from->to). `price_eur_per_mwh[bus]` is the marginal value of energy at a terminal bus; `limits_mw[j]` the thermal limit of AC branch j (<= 0 = none)."""
    for l in links:
        if l.kind != "HVDC":
            raise ValueError(f"{l.id}: only HVDC interconnectors are dispatchable; an HVAC tie's flow is set by the network, not by the router")
    contracts = contracts or {}
    m = len(links)
    base_theta, f0 = dc_power_flow(net)
    caps = []
    for l in links:
        cap = l.cap_mw
        if l.contract is not None:
            c = contracts.get(l.contract)
            if c is None or not (c.start <= t < c.end):
                cap = 0.0                                              # no valid contract at this time: the link may not be used
            else:
                cap = min(cap, c.max_mw)
        caps.append(cap)
    # forward and reverse transfers are separate non-negative variables: converter losses apply to whichever end receives, so one signed variable cannot model them
    Pf = np.stack([ptdf_injection(net, l.from_bus, l.to_bus, l.loss_frac) for l in links], axis=1) if m else np.zeros((len(f0), 0))
    Pr = np.stack([ptdf_injection(net, l.to_bus, l.from_bus, l.loss_frac) for l in links], axis=1) if m else np.zeros((len(f0), 0))
    P = np.hstack([Pf, Pr])
    pr = lambda b: price_eur_per_mwh.get(b, 0.0)
    value = np.array([(1.0 - l.loss_frac) * pr(l.to_bus) - pr(l.from_bus) for l in links] + [(1.0 - l.loss_frac) * pr(l.from_bus) - pr(l.to_bus) for l in links])
    live = net.branch[:, BR_STATUS] > 0
    lim = np.where((limits_mw > 0) & live)[0]
    A = np.vstack([P[lim], -P[lim]]) if m else np.zeros((0, 0))
    bounds = [(0.0, c) for c in caps] * 2
    margin = np.ones(len(limits_mw))               # DC knows MW only; the AC referee sees MVA. If AC loading exceeds the limit the DC limits are tightened and the LP re-solved.
    sch = None
    for it in range(max_refine + 1):
        eff = limits_mw * margin
        ub = np.concatenate([eff[lim] - f0[lim], eff[lim] + f0[lim]])
        res = linprog(-value, A_ub=A, b_ub=ub, bounds=bounds, method="highs") if m else None
        if m == 0 or res.status != 0:
            over = [int(j) for j in lim if abs(f0[j]) > eff[j] + 1e-9]
            return Schedule(False, {l.id: 0.0 for l in links}, 0.0, float(np.max(np.abs(f0[lim]) / limits_mw[lim])) if len(lim) else 0.0, over,
                            "no HVDC set-point satisfies the thermal limits of the AC network" if m else "no HVDC links")
        x = res.x
        p = x[:m] - x[m:]                                   # signed set-point, + = from -> to
        flows = f0 + P @ x
        util = np.abs(flows[lim]) / limits_mw[lim] if len(lim) else np.array([0.0])
        binding = [int(lim[i]) for i in np.where(util > 0.999 * margin[lim])[0]]
        sch = Schedule(True, {l.id: float(v) for l, v in zip(links, p)}, float(value @ x), float(util.max()), binding)
        if not ac_verify:
            return sch
        sch.ac = ac_check(net, links, p, limits_mw)
        sch.ac["refinements"] = it
        if not sch.ac["converged"] or sch.ac["max_branch_loading"] <= 1.0 + 1e-3:
            break
        over = sch.ac["loading"] > 1.0 + 1e-3                            # tighten only the branches the referee found overloaded
        margin = np.where(over, margin * 0.99 / np.maximum(sch.ac["loading"], 1e-9), margin)
    return sch


def ac_check(net: Network, links: list[Interconnector], p_mw: np.ndarray, limits_mw: np.ndarray) -> dict:
    """Referee: apply the HVDC injections to a copy of the network and run the full AC power flow."""
    out = copy.deepcopy(net)
    for l, p in zip(links, p_mw):
        out.bus[l.from_bus, PD] += p
        out.bus[l.to_bus, PD] -= p * (1.0 - l.loss_frac)
    try:
        pf = ac_power_flow(out)
    except PowerFlowError as e:
        return {"converged": False, "error": str(e)}
    s = np.maximum(np.hypot(pf.p_from, pf.q_from), np.hypot(pf.p_to, pf.q_to))
    lim = limits_mw > 0
    vm = np.abs(pf.v)
    load = np.where(lim, s / np.where(lim, limits_mw, 1.0), 0.0)
    return {"converged": True, "loading": load, "max_branch_loading": float(load.max()) if lim.any() else 0.0, "min_vm": float(vm.min()), "max_vm": float(vm.max()),
            "loss_mw": float(pf.p_from.sum() + pf.p_to.sum())}


def hvac_check(net: Network, limits_mw: np.ndarray) -> dict:
    """HVAC ties are not dispatchable: report their physics-determined flows and any overload the HVDC schedule has to relieve."""
    _, f = dc_power_flow(net)
    lim = np.where(limits_mw > 0)[0]
    over = {int(j): float(abs(f[j]) - limits_mw[j]) for j in lim if abs(f[j]) > limits_mw[j] + 1e-9}
    return {"flows_mw": f, "overloads_mw": over}
