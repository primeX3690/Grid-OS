"""Layer 1/4 — full cascading-failure model on a bus-level network (initial outage -> redistribution -> next trip -> ...).

Mechanisms, all event-driven (the clock jumps to the next protection operation):
  * line overload: inverse-time thermal accumulator  heat += ((L/100)^2 - 1) dt  (cools when L <= 100 %), trip at `line_k`;
    instantaneous trip at `inst_pct`.
  * islanding: every connected component is balanced on its own. Governors (primary response) share the imbalance over online
    generators by headroom / output; remaining deficit -> idealised UFLS (uniform shed, exactly enough + 1 %); remaining surplus
    -> governors back down toward zero (over-frequency tripping is not modelled). An island with no generator, or whose AC power flow does not
    converge (voltage collapse), blacks out.
  * generator trips that load lines: every generator trip (initiating, under-voltage < `uv_pu` for
    `uv_delay_s`) changes the injections, the next solve redistributes the flow, and any line that crosses 100 % afterwards is
    tagged with the event that made it overload (`overload_cause`).
  * optional GRID-OS guard: when a line is overloaded and no trip is imminent, shed the loads with the best sensitivity per MW
    (DC power-flow sensitivities, bounded by `guard_max_shed_frac`) until every line is back below `guard_target_pct`.
Idealisations (stated in docs/CASCADE.md): no dynamics inside an event (steady-state per step), uniform UFLS, no relay failures or
hidden-failure model, no reactive-power-driven generator limits except the under-voltage trip, quasi-instant guard action.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .powerflow import B_I, B_TYPE, BR_STATUS, F_BUS, G_BUS, G_STATUS, PD, PG, PMAX, PQ, PV, QD, REF, T_BUS, Network, PowerFlowError, ac_power_flow, dc_power_flow, _idx
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class CascadeConfig:
    line_k: float = 20.0                  # thermal accumulator limit (units of (L^2-1)*s): 150 % trips in 16 s, 120 % in 45 s, 110 % in 95 s
    inst_pct: float = 180.0
    uv_pu: float = 0.80
    uv_delay_s: float = 3.0
    horizon_s: float = 900.0
    guard: bool = False
    guard_target_pct: float = 95.0
    guard_trigger_pct: float = 105.0
    guard_max_shed_frac: float = 0.15
    guard_decision_s: float = 0.5
    max_events: int = 400


@dataclass
class CascadeResult:
    events: list
    lost_load_mw: float
    served_load_mw: float
    initial_load_mw: float
    tripped_lines: list
    tripped_gens: list
    blackout_buses: list
    guard_shed_mw: float
    final_loading: np.ndarray
    converged: bool
    stopped: bool

    @property
    def depth(self) -> int:
        return sum(1 for e in self.events if e["kind"] in ("LINE_TRIP", "GEN_TRIP"))

    def chain(self) -> list[str]:
        return [f"t={e['t']:.1f}s {e['kind']}: {e['detail']}" + (f"  <- #{e['cause']}" if e.get("cause") is not None else "") for e in self.events]


class Cascade:
    def __init__(self, net: Network, cfg: CascadeConfig | None = None):
        self.cfg = cfg or CascadeConfig()
        self.net = net.copy()
        self.n = net.n
        self.ix = _idx(net)
        self.f = np.array([self.ix[int(b)] for b in net.branch[:, F_BUS]]); self.t = np.array([self.ix[int(b)] for b in net.branch[:, T_BUS]])
        self.pd0, self.qd0 = net.bus[:, PD].copy(), net.bus[:, QD].copy()
        self.served = np.ones(self.n)                     # fraction of the original load still served at each bus
        self.dead = np.zeros(self.n, bool)
        base = ac_power_flow(net)
        self.pg = net.gen[:, PG].copy()
        slack_gens = [gi for gi, g in enumerate(net.gen) if net.bus[self.ix[int(g[G_BUS])], B_TYPE] == REF and g[G_STATUS] > 0]
        for gi in slack_gens:
            self.pg[gi] = base.slack_p_mw
        self.loss_frac = base.loss_mw / max(float(self.pd0.sum()), 1e-9)
        self.pmax = np.where(net.gen[:, PMAX] > 1e3, 1.25 * np.maximum(self.pg, 1.0), np.maximum(net.gen[:, PMAX], self.pg))
        self.gon = net.gen[:, G_STATUS] > 0
        self.events: list = []
        self.t_now = 0.0
        self.heat = np.zeros(net.branch.shape[0])
        self.uv_t = np.zeros(net.gen.shape[0])
        self.loading = np.zeros(net.branch.shape[0])
        self.last_cause: int | None = None
        self.overload_since: dict = {}                    # line -> event index that first pushed it above 100 %
        self.guard_shed = 0.0
        self.vm = np.ones(self.n)
        self.converged = True

    # ---- bookkeeping -----------------------------------------------------------------------------------------------
    def _ev(self, kind: str, detail: str, cause: int | None = None, **extra) -> int:
        self.events.append({"i": len(self.events), "t": round(self.t_now, 3), "kind": kind, "detail": detail, "cause": cause, **extra})
        return len(self.events) - 1

    def _components(self) -> np.ndarray:
        live = np.where(self.net.branch[:, BR_STATUS] > 0)[0]
        A = coo_matrix((np.ones(len(live)), (self.f[live], self.t[live])), shape=(self.n, self.n))
        return connected_components(A, directed=False)[1]

    # ---- one steady-state solve of every island ----------------------------------------------------------------------
    def solve(self) -> None:
        lab = self._components()
        loading = np.zeros(self.net.branch.shape[0])
        self.vm = np.ones(self.n)
        gbus = np.array([self.ix[int(g[G_BUS])] for g in self.net.gen])
        for c in np.unique(lab):
            buses = np.where((lab == c) & ~self.dead)[0]
            if len(buses) == 0:
                continue
            gi = [g for g in range(len(gbus)) if self.gon[g] and lab[gbus[g]] == c and not self.dead[gbus[g]]]
            load_nom = float((self.pd0[buses] * self.served[buses]).sum())
            if not gi:
                if load_nom > 1e-9 or len(buses) > 0:
                    self._blackout(buses, "island without generation", load_nom)
                continue
            self._balance(buses, gi, lab, c)
            ok = self._island_pf(buses, gi, loading)
            if not ok:
                self._blackout(buses, "voltage collapse (power flow diverged)", float((self.pd0[buses] * self.served[buses]).sum()))
        self.loading = loading

    def _blackout(self, buses, why: str, mw: float) -> None:
        self.dead[buses] = True
        self.served[buses] = 0.0
        for g in range(len(self.pg)):
            if self.gon[g] and self.dead[self.ix[int(self.net.gen[g, G_BUS])]]:
                self.gon[g] = False
        self.last_cause = self._ev("BLACKOUT", f"{len(buses)} buses, {mw:.0f} MW: {why}", self.last_cause, buses=[int(self.net.bus[b, B_I]) for b in buses], mw=mw)

    def _balance(self, buses, gi: list, lab, c) -> None:
        """Governors, then UFLS (deficit) or over-frequency trips (surplus), inside one island."""
        for _ in range(6):
            gi = [g for g in gi if self.gon[g]]
            if not gi:
                return
            load = float((self.pd0[buses] * self.served[buses]).sum())
            loss = self.loss_frac * load                               # loss allowance from the base case; the slack absorbs the difference
            gen = float(self.pg[gi].sum())
            imb = load + loss - gen
            if abs(imb) < 0.003 * max(load, 1.0):                      # within 0.3 % of the island load: slack absorbs it
                return
            if imb > 0:                                                # deficit: primary response up
                head = np.array([max(self.pmax[g] - self.pg[g], 0.0) for g in gi])
                take = min(imb, head.sum())
                if head.sum() > 0:
                    self.pg[gi] += take * head / head.sum()
                rest = imb - take
                if rest > 1e-6:                                        # UFLS: uniform shed, exactly enough + 1 %
                    frac = min(1.0, (rest + 0.01 * load) / max(load, 1e-9))
                    self.served[buses] *= (1.0 - frac)
                    self.last_cause = self._ev("UFLS", f"island shed {frac * 100:.1f} % of its load ({rest:.0f} MW deficit)", self.last_cause, mw=rest)
                return
            surplus = -imb                                             # surplus: primary response down, then over-frequency trips
            floor = np.zeros(len(gi))
            room = np.maximum(self.pg[gi] - floor, 0.0)
            cut = min(surplus, room.sum())
            self.pg[gi] -= cut * room / max(room.sum(), 1e-9)
            return

    def _island_pf(self, buses, gi: list, loading) -> bool:
        net = self.net.copy()
        net.bus[:, PD] = self.pd0 * self.served
        net.bus[:, QD] = self.qd0 * self.served
        for g in range(net.gen.shape[0]):
            net.gen[g, PG] = self.pg[g] if self.gon[g] else 0.0
            net.gen[g, G_STATUS] = 1 if (self.gon[g] and g in gi) else 0
        keep = np.array(sorted(buses))
        ref_g = max(gi, key=lambda g: self.pmax[g])
        ref_bus = self.ix[int(net.gen[ref_g, G_BUS])]
        types = np.full(self.n, PQ, int)
        for g in gi:
            types[self.ix[int(net.gen[g, G_BUS])]] = PV
        types[ref_bus] = REF
        net.bus[:, B_TYPE] = types
        sub = net.subnetwork(keep)
        sub.branch[:, BR_STATUS] = np.where(self.net.branch[np.isin(self.f, keep) & np.isin(self.t, keep), BR_STATUS] > 0, 1, 0)
        if len(keep) == 1:
            return True
        try:
            r = ac_power_flow(sub)
        except PowerFlowError:
            return False
        for _ in range(4):                                             # slack outside its range -> push the excess onto the other units
            sg = ref_g
            if self.pmax[sg] + 1e-6 >= r.slack_p_mw >= -1e-6 or len(gi) == 1:
                break
            tgt = min(max(r.slack_p_mw, 0.0), self.pmax[sg]); ex = r.slack_p_mw - tgt
            others = [g for g in gi if g != sg]
            head = np.array([max(self.pmax[g] - self.pg[g], 0.0) if ex > 0 else self.pg[g] for g in others])
            if head.sum() <= 1e-9:
                break
            self.pg[others] += np.sign(ex) * min(abs(ex), head.sum()) * head / head.sum()
            for g in others:
                sub.gen[np.where(sub.gen[:, G_BUS] == self.net.gen[g, G_BUS])[0], PG] = self.pg[g]
            try:
                r = ac_power_flow(sub)
            except PowerFlowError:
                return False
        self.pg[ref_g] = min(max(r.slack_p_mw, 0.0), self.pmax[ref_g])
        mask = np.isin(self.f, keep) & np.isin(self.t, keep)
        loading[mask] = np.nan_to_num(r.loading_pct)
        self.vm[keep] = r.vm
        return True

    # ---- protection timers ----------------------------------------------------------------------------------------------
    def _next_events(self):
        """(dt, kind, index) of the earliest protection operation, or None."""
        c, best = self.cfg, None
        for k, L in enumerate(self.loading):
            if self.net.branch[k, BR_STATUS] == 0:
                continue
            if L >= c.inst_pct:
                cand = (0.0, "line", k)
            elif L > 100.0:
                rate = (L / 100.0) ** 2 - 1.0
                cand = (max((c.line_k - self.heat[k]) / rate, 0.0), "line", k)
            else:
                continue
            best = cand if best is None or cand[0] < best[0] else best
        for g in range(len(self.pg)):
            if self.gon[g] and self.vm[self.ix[int(self.net.gen[g, G_BUS])]] < c.uv_pu:
                cand = (max(c.uv_delay_s - self.uv_t[g], 0.0), "gen_uv", g)
                best = cand if best is None or cand[0] < best[0] else best
        return best

    def _advance(self, dt: float) -> None:
        c = self.cfg
        for k, L in enumerate(self.loading):
            if self.net.branch[k, BR_STATUS] == 0:
                continue
            self.heat[k] = max(0.0, self.heat[k] + (((L / 100.0) ** 2 - 1.0) * dt if L > 100.0 else -0.05 * c.line_k / 60.0 * dt))
        for g in range(len(self.pg)):
            low = self.gon[g] and self.vm[self.ix[int(self.net.gen[g, G_BUS])]] < c.uv_pu
            self.uv_t[g] = self.uv_t[g] + dt if low else 0.0
        self.t_now += dt

    def _note_overloads(self) -> None:
        for k, L in enumerate(self.loading):
            if self.net.branch[k, BR_STATUS] and L > 100.0 and k not in self.overload_since:
                self.overload_since[k] = self.last_cause
            elif L <= 100.0:
                self.overload_since.pop(k, None)

    # ---- GRID-OS guard ----------------------------------------------------------------------------------------------------
    def _guard(self) -> bool:
        c = self.cfg
        worst = int(np.argmax(self.loading))
        if self.loading[worst] < c.guard_trigger_pct:
            return False
        load_total = float((self.pd0 * self.served).sum())
        budget = c.guard_max_shed_frac * float((self.pd0).sum()) - self.guard_shed
        shed_here = 0.0
        for _ in range(60):
            over = [k for k in np.argsort(-self.loading) if self.loading[k] > c.guard_target_pct and self.net.branch[k, BR_STATUS]]
            if not over or budget - shed_here <= 1e-6:
                break
            k = over[0]
            cand = [b for b in range(self.n) if self.pd0[b] * self.served[b] > 1.0 and not self.dead[b]]
            order = sorted(((s, b) for b, s in self._relief(k, cand).items() if s > 1e-4), reverse=True)
            if not order:
                break
            _, b = order[0]
            step = min(self.pd0[b] * self.served[b], budget - shed_here, max(5.0, 0.2 * self.pd0[b]))
            self.served[b] *= 1.0 - step / max(self.pd0[b] * self.served[b], 1e-9)
            shed_here += step
            self.solve_quiet()
        if shed_here > 0:
            self.guard_shed += shed_here
            self.t_now += c.guard_decision_s
            self.last_cause = self._ev("GUARD_SHED", f"GRID-OS shed {shed_here:.0f} MW; max loading now {np.nanmax(self.loading):.0f} %", self.last_cause, mw=shed_here)
            return True
        return False

    def _relief(self, k: int, cand: list) -> dict:
        """MW of |flow| removed from line k per MW of load shed at each candidate bus (DC power-flow sensitivities)."""
        n0 = self.net.copy()
        n0.bus[:, PD] = self.pd0 * self.served
        for g in range(n0.gen.shape[0]):
            n0.gen[g, PG] = self.pg[g] if self.gon[g] else 0.0
            n0.gen[g, G_STATUS] = 1 if (self.gon[g] and not self.dead[self.ix[int(n0.gen[g, G_BUS])]]) else 0
        out = {}
        try:
            _, f0 = dc_power_flow(n0)
            for b in cand[:40]:
                n1 = n0.copy(); n1.bus[b, PD] -= 1.0
                _, f1 = dc_power_flow(n1)
                out[b] = abs(f0[k]) - abs(f1[k])
        except Exception:
            return {}
        return out

    def solve_quiet(self) -> None:
        n_ev = len(self.events)
        self.solve()
        self._note_overloads()

    # ---- the cascade ------------------------------------------------------------------------------------------------------
    def run(self, line_outages: tuple = (), gen_outages: tuple = ()) -> CascadeResult:
        c = self.cfg
        initial = float(self.pd0.sum())
        for k in line_outages:
            self.net.branch[k, BR_STATUS] = 0
            self.last_cause = self._ev("INITIATING", f"line {int(self.net.branch[k, F_BUS])}-{int(self.net.branch[k, T_BUS])} outage", None, line=int(k))
        for g in gen_outages:
            self.gon[g] = False
            self.last_cause = self._ev("INITIATING", f"generator at bus {int(self.net.gen[g, G_BUS])} outage ({self.pg[g]:.0f} MW)", None, gen=int(g))
        self.solve_quiet()
        guard_done = False
        while len(self.events) < c.max_events:
            nxt = self._next_events()
            if c.guard and nxt is not None and nxt[0] > c.guard_decision_s + 1e-9:
                if self._guard():
                    continue
            if nxt is None or self.t_now + nxt[0] > c.horizon_s:
                break
            dt, kind, idx = nxt
            self._advance(dt)
            if kind == "line":
                self.net.branch[idx, BR_STATUS] = 0
                src = self.overload_since.get(idx)
                self.last_cause = self._ev("LINE_TRIP", f"line {int(self.net.branch[idx, F_BUS])}-{int(self.net.branch[idx, T_BUS])} at {self.loading[idx]:.0f} % load",
                                           src, line=int(idx), loading=float(self.loading[idx]))
                self.heat[idx] = 0.0
            else:
                self.gon[idx] = False
                self.last_cause = self._ev("GEN_TRIP", f"generator at bus {int(self.net.gen[idx, G_BUS])} under-voltage ({self.pg[idx]:.0f} MW)", self.last_cause, gen=int(idx))
            self.solve_quiet()
        served = float((self.pd0 * self.served).sum())
        return CascadeResult(self.events, initial - served, served, initial,
                             [e["line"] for e in self.events if e["kind"] == "LINE_TRIP"],
                             [e["gen"] for e in self.events if e["kind"] == "GEN_TRIP"],
                             [int(self.net.bus[b, B_I]) for b in np.where(self.dead)[0]], self.guard_shed, self.loading.copy(), self.converged,
                             not any(e["kind"] in ("LINE_TRIP", "GEN_TRIP") and e["t"] > 0 for e in self.events[-1:]))
