"""Layer 1/4 — multi-terminal HVDC (MTDC) and bipole links.

MTDC: a DC network of converter terminals joined by resistive cables, solved quasi-steady (per-unit, Vdc base = 1.0, P base in MW).
  Terminal modes   P      : constant DC-side power (ramped), optionally with AC-frequency support  P = P0 + Kf * df_pu(area)
                   DROOP  : P = P0 + kd * (V0 - Vdc)          (DC-voltage droop; several terminals share a disturbance by 1/slope)
                   VDC    : holds Vdc = V0 (slack); power is whatever balances the DC network
  Saturation       a DROOP/VDC terminal that would exceed its rating is pinned at the rating and becomes a constant-power terminal;
                   if no voltage-forming terminal is left in a DC island the island is blocked (no DC voltage reference).
  Outages          terminal trip, DC cable trip (islanding handled per DC island).
  AC side          the same convention as HVDCController: `msys.hvdc_import_mw[area]` receives -P_ac of every terminal in the area.
Bipole: two poles, each an ordinary HVDCLink of half the rating, so HVDCController and CoupledGrid use them unchanged. Adds pole outage,
  short-term overload of the healthy pole, and the ground/metallic-return current of monopole operation.
RMS-level model: no DC-capacitor dynamics for MTDC (the existing DCLineModel covers two-terminal transients), no DC breakers, no EMT;
parameters illustrative. Terminal losses: fixed + proportional.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import fsolve

from .hvdc import HVDCLink


@dataclass
class DCTerminal:
    name: str
    area: str
    rating_mw: float = 400.0
    mode: str = "P"                        # P | DROOP | VDC
    p_order_mw: float = 0.0                # + : AC -> DC (rectifier, power injected into the DC grid)
    droop_mw_per_pu: float = 0.0           # DROOP slope (MW per pu of Vdc)
    v_ref: float = 1.0
    freq_gain_mw_per_pu: float = 0.0       # AC-frequency support: P = P0 + K * df_pu(area)  (df < 0 -> less power into the DC grid)
    ramp_mw_s: float = 100.0
    loss_fixed_mw: float = 0.5
    loss_frac: float = 0.01
    in_service: bool = True
    # results
    p_dc_mw: float = 0.0                   # power into the DC network
    p_ac_mw: float = 0.0                   # power drawn from the AC area (+) / injected into it (-)
    limited: bool = False
    _p_cmd: float = 0.0

    def loss_mw(self, p_dc: float) -> float:
        return (self.loss_fixed_mw + self.loss_frac * abs(p_dc)) if abs(p_dc) > 1e-9 else 0.0

    def ac_from_dc(self, p_dc: float) -> float:
        return p_dc + self.loss_mw(p_dc)                     # rectifier draws more than it injects; inverter delivers less than it receives


@dataclass
class DCCable:
    a: str
    b: str
    r_pu: float = 0.01                     # on V base 1.0 and P base `p_base_mw`
    in_service: bool = True
    flow_mw: float = 0.0
    loss_mw: float = 0.0


class MTDCError(Exception):
    pass


@dataclass
class MTDCNetwork:
    terminals: dict[str, DCTerminal]
    cables: list[DCCable]
    p_base_mw: float = 100.0
    v: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    islands: list = field(default_factory=list)
    blocked: set = field(default_factory=set)

    # ---- topology ---------------------------------------------------------------------------------------------
    def _islands(self) -> list[list[str]]:
        names = [n for n, t in self.terminals.items() if t.in_service]
        parent = {n: n for n in names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for c in self.cables:
            if c.in_service and c.a in parent and c.b in parent:
                parent[find(c.a)] = find(c.b)
        groups: dict = {}
        for n in names:
            groups.setdefault(find(n), []).append(n)
        return list(groups.values())

    # ---- solve one island ---------------------------------------------------------------------------------------
    def _solve_island(self, nodes: list[str], orders: dict, pinned: dict) -> tuple[dict, dict]:
        """Newton/fsolve on the DC node voltages. Returns (V, P_dc per terminal in MW)."""
        idx = {n: i for i, n in enumerate(nodes)}
        k = len(nodes)
        G = np.zeros((k, k))
        for c in self.cables:
            if c.in_service and c.a in idx and c.b in idx:
                g = 1.0 / c.r_pu
                i, j = idx[c.a], idx[c.b]
                G[i, i] += g; G[j, j] += g; G[i, j] -= g; G[j, i] -= g
        slack = [n for n in nodes if self.terminals[n].mode == "VDC" and n not in pinned]
        free_ctrl = [n for n in nodes if (self.terminals[n].mode in ("DROOP", "VDC")) and n not in pinned]
        if not free_ctrl:
            tot = sum(pinned.get(n, orders[n]) for n in nodes)
            if abs(tot) > 1e-6 and len(nodes) > 0:
                raise MTDCError("no DC-voltage-forming terminal left in island")

        def pdc(n, V):
            t = self.terminals[n]
            if n in pinned:
                return pinned[n]
            if t.mode == "DROOP":
                return orders[n] + t.droop_mw_per_pu * (t.v_ref - V[idx[n]])
            if t.mode == "VDC":
                return None                      # slack: determined by KCL
            return orders[n]

        def residual(x):
            V = np.array(x)
            for n in slack:
                V[idx[n]] = self.terminals[n].v_ref
            r = np.zeros(k)
            I = G @ V                             # current leaving each node into the cables
            for n in nodes:
                p = pdc(n, V)
                if p is None:
                    r[idx[n]] = V[idx[n]] - self.terminals[n].v_ref
                else:
                    r[idx[n]] = I[idx[n]] - (p / self.p_base_mw) / V[idx[n]]
            return r
        sol, info, ier, msg = fsolve(residual, np.ones(k), full_output=True, xtol=1e-12)
        if ier != 1 or np.any(sol < 0.5) or np.any(sol > 1.5):
            raise MTDCError("DC voltage collapse: no feasible operating point (power orders exceed what the remaining terminals can supply)")
        V = {n: float(sol[idx[n]]) for n in nodes}
        I = G @ sol
        P = {}
        for n in nodes:
            p = pdc(n, sol)
            P[n] = float(I[idx[n]] * sol[idx[n]] * self.p_base_mw) if p is None else float(p)
        return V, P

    # ---- full network step ---------------------------------------------------------------------------------------
    def solve(self, orders: dict) -> None:
        orders = {n: max(-t.rating_mw, min(t.rating_mw, orders.get(n, 0.0))) for n, t in self.terminals.items()}   # an order beyond the rating is clipped, not an event
        self.v, self.islands, self.blocked = {}, self._islands(), set()
        for t in self.terminals.values():
            if not t.in_service:
                t.p_dc_mw = t.p_ac_mw = 0.0
        for isl in self.islands:
            pinned: dict = {}
            for _ in range(len(isl) + 1):
                try:
                    V, P = self._solve_island(isl, orders, pinned)
                except MTDCError as e:
                    self.blocked.update(isl)
                    self.log.append(("BLOCK", f"island {isl}: {e}"))
                    for n in isl:
                        self.terminals[n].p_dc_mw = self.terminals[n].p_ac_mw = 0.0
                    break
                over = [n for n in isl if n not in pinned and abs(P[n]) > self.terminals[n].rating_mw + 1e-9]
                if not over:
                    self.v.update(V)
                    for n in isl:
                        t = self.terminals[n]
                        t.p_dc_mw, t.p_ac_mw, t.limited = P[n], t.ac_from_dc(P[n]), n in pinned
                    break
                worst = max(over, key=lambda n: abs(P[n]) - self.terminals[n].rating_mw)
                pinned[worst] = float(np.sign(P[worst]) * self.terminals[worst].rating_mw)
                self.log.append(("LIMIT", f"{worst} reached its rating ({pinned[worst]:+.0f} MW); no longer forms DC voltage"))
        self._cable_flows()

    def _cable_flows(self) -> None:
        for c in self.cables:
            if c.in_service and c.a in self.v and c.b in self.v:
                i = (self.v[c.a] - self.v[c.b]) / c.r_pu
                c.flow_mw = float(i * self.v[c.a] * self.p_base_mw)           # a -> b at the a end
                c.loss_mw = float(c.r_pu * i * i * self.p_base_mw)
            else:
                c.flow_mw = c.loss_mw = 0.0

    # ---- reporting -----------------------------------------------------------------------------------------------
    @property
    def cable_loss_mw(self) -> float:
        return sum(c.loss_mw for c in self.cables)

    def balance_error_mw(self) -> float:
        """Sum of DC-side terminal powers minus DC cable losses (0 for every solved island)."""
        live = [t for t in self.terminals.values() if t.in_service and t.name in self.v]
        return float(sum(t.p_dc_mw for t in live) - self.cable_loss_mw)

    def trip_terminal(self, name: str) -> None:
        self.terminals[name].in_service = False
        self.log.append(("TERMINAL_TRIP", name))

    def trip_cable(self, a: str, b: str) -> None:
        for c in self.cables:
            if {c.a, c.b} == {a, b} and c.in_service:
                c.in_service = False
                self.log.append(("CABLE_TRIP", f"{a}-{b}"))
                return
        raise KeyError((a, b))


@dataclass
class MTDCController:
    """Plugs an MTDCNetwork into MultiAreaSystem.hvdc (same `step(msys, dt)` interface as HVDCController)."""
    net: MTDCNetwork
    enabled: bool = True
    events: list = field(default_factory=list)

    def step(self, msys, dt: float) -> None:
        orders = {}
        for n, t in self.net.terminals.items():
            if not t.in_service:
                orders[n] = 0.0
                continue
            a = msys.areas[t.area]
            df = (a.f - a.f_nom) / a.f_nom if a.energized else 0.0
            target = t.p_order_mw + (t.freq_gain_mw_per_pu * df if self.enabled else 0.0)      # low frequency -> export less / import more
            target = max(-t.rating_mw, min(t.rating_mw, target))
            rate = t.ramp_mw_s * dt
            t._p_cmd += max(-rate, min(rate, target - t._p_cmd))
            orders[n] = t._p_cmd
        nlog = len(self.net.log)
        self.net.solve(orders)
        for e in self.net.log[nlog:]:
            self.events.append((round(msys.t, 2), *e))
        contrib: dict = {}
        for t in self.net.terminals.values():
            a = msys.areas[t.area]
            contrib[t.area] = contrib.get(t.area, 0.0) + (-t.p_ac_mw if a.energized and t.in_service else 0.0)
        msys.hvdc_import_mw = contrib


# ---- bipole ----------------------------------------------------------------------------------------------------------
@dataclass
class BipoleLink:
    """Bipole = two pole links of rating/2 each. `.links` plugs straight into HVDCController / CoupledGrid(hvdc=...).
    Healthy pole may carry `overload` x its rating for `overload_s` seconds after the other pole is lost (then runs back)."""
    name: str
    from_area: str
    to_area: str
    rating_mw: float = 800.0
    from_bus: int | None = None
    to_bus: int | None = None
    overload: float = 1.2
    overload_s: float = 600.0
    vdc_kv: float = 500.0                  # pole-to-ground voltage (+-); only used for the ground-current figure
    ground_limit_ka: float = 1.0
    mode: str = "CONST_P"
    droop_mw_per_pu: float = 0.0
    technology: str = "LCC"
    ramp_mw_s: float = 50.0
    order_mw: float = 0.0
    links: list = field(default_factory=list)
    log: list = field(default_factory=list)
    _t_pole_out: float | None = None

    def __post_init__(self) -> None:
        if not self.links:
            for i, tag in enumerate(("P", "N")):
                self.links.append(HVDCLink(f"{self.name}-{tag}", self.from_area, self.to_area, self.from_bus, self.to_bus,
                                           rating_mw=self.rating_mw / 2, mode=self.mode, droop_mw_per_pu=self.droop_mw_per_pu / 2,
                                           technology=self.technology, ramp_mw_s=self.ramp_mw_s / 2, emergency=False))
        self._nominal_pole = self.rating_mw / 2
        self._poles_in = [True, True]

    @property
    def poles_in_service(self) -> int:
        return sum(self._poles_in)

    def set_order(self, p_mw: float, t: float = 0.0) -> None:
        self.order_mw = max(-self.rating_mw, min(self.rating_mw, p_mw))
        self._distribute(t)

    def _distribute(self, t: float) -> None:
        n = self.poles_in_service
        for L, on in zip(self.links, self._poles_in):
            if on:
                cap = L.rating_mw
                L.set_order(self.order_mw / n if n else 0.0)
                L.set_order(max(-cap, min(cap, self.order_mw / n)))
            else:
                L.set_order(0.0)

    def trip_pole(self, k: int, t: float = 0.0) -> float:
        """Lose pole k (0 or 1). Returns the DC power order that the remaining pole is asked to carry."""
        if not self._poles_in[k]:
            return 0.0
        self._poles_in[k] = False
        L = self.links[k]
        L.rating_mw = 0.0; L.p_actual = 0.0; L.set_order(0.0)
        self._t_pole_out = t
        other = self.links[1 - k]
        if self._poles_in[1 - k] and self.overload > 1.0:
            other.rating_mw = self._nominal_pole * self.overload
        self.log.append((round(t, 2), "POLE_TRIP", f"pole {k} lost; {self.poles_in_service} pole(s) left, ground return in use"))
        self._distribute(t)
        return other.p_order_mw

    def update(self, t: float) -> None:
        """Call each step: ends the healthy pole's short-term overload after `overload_s`."""
        if self._t_pole_out is not None and t - self._t_pole_out >= self.overload_s:
            for L, on in zip(self.links, self._poles_in):
                if on and L.rating_mw > self._nominal_pole + 1e-9:
                    L.rating_mw = self._nominal_pole
                    self.log.append((round(t, 2), "OVERLOAD_END", "healthy pole back to continuous rating"))
                    self._distribute(t)

    @property
    def p_total_mw(self) -> float:
        return sum(L.p_actual for L in self.links)

    def ground_current_ka(self) -> float:
        """|I_P - I_N|; I = P / (2 * Vpole) per pole. 0 when balanced (bipole), the full pole current in monopole operation."""
        i = [L.p_actual / (self.vdc_kv * 2) if on else 0.0 for L, on in zip(self.links, self._poles_in)]       # MW / kV = kA
        return abs(i[0] - i[1])

    @property
    def ground_over_limit(self) -> bool:
        return self.ground_current_ka() > self.ground_limit_ka

    @property
    def max_transfer_mw(self) -> float:
        return sum(L.rating_mw for L, on in zip(self.links, self._poles_in) if on)
