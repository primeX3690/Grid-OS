"""Layer 1 — co-simulation: bus-level AC power flow <-> multi-area frequency twin.

Frequency twin -> power flow : every bus load is scaled by its zone's served demand (frequency response and load
                               shedding included); every generator by its zone's actual output.
Power flow -> frequency twin : network losses (added to each zone's load), AC-tie stiffness derived from the
                               boundary branches (T = sum baseMVA/x), protective branch trips, and islanding
                               (islanded load is shed, islanded generation is tripped).
Exchange interval is coarse (default 0.5 s) — a loose co-simulation, not an electromagnetic-transient model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from gridos.common.types import GenKind, Priority
from .area import Area
from .components import Generator, LoadBlock
from .multiarea import MultiAreaSystem
from .powerflow import (B_I, B_TYPE, BR_STATUS, BR_X, F_BUS, G_BUS, G_STATUS, PD, PG, PMAX, QD, REF, T_BUS, TAP,
                        Network, PowerFlowError, _idx, ac_power_flow, ac_power_flow_vdep)


def areas_from_network(net: Network, zones: list[list[int]], names: list[str] | None = None,
                       priority_by_bus: dict | None = None):
    """Build one Area per zone from the network's generators and load buses (consistent initial dispatch)."""
    pf = ac_power_flow(net)
    ix = _idx(net)
    zone_of = np.empty(net.n, dtype=int)
    for z, buses in enumerate(zones):
        zone_of[buses] = z
    areas, kinds = {}, [GenKind.GAS, GenKind.HYDRO, GenKind.THERMAL]
    zname = names or [f"Z{z}" for z in range(len(zones))]
    for z in range(len(zones)):
        areas[zname[z]] = Area(zname[z])
    for gi, g in enumerate(net.gen):
        if g[G_STATUS] <= 0:
            continue
        b = ix[int(g[G_BUS])]
        is_slack = net.bus[b, B_TYPE] == REF
        p0 = pf.slack_p_mw if is_slack else g[PG]
        pmax = 1.6 * p0 if g[PMAX] > 1e6 else max(g[PMAX], 1.3 * p0)
        kind = GenKind.THERMAL if is_slack else kinds[gi % 2]
        h = 5.0 if is_slack else (4.0 if kind == GenKind.GAS else 3.0)
        a = areas[zname[zone_of[b]]]
        a.generators.append(Generator(f"g{gi}", kind, pmax, inertia_h=h, droop_r=0.05, tg=8.0 if is_slack else 5.0,
                                      p_set=p0, p=p0))
    li = 0
    for b in range(net.n):
        if net.bus[b, PD] > 0:
            bid = int(net.bus[b, B_I])
            prio = priority_by_bus[bid] if priority_by_bus and bid in priority_by_bus else Priority(li % 4)
            areas[zname[zone_of[b]]].loads.append(LoadBlock(f"bus{bid}", net.bus[b, PD], prio))
            li += 1
    return areas


@dataclass
class CoupledState:
    t: float
    converged: bool
    min_vm: float = float("nan")
    max_loading: float = float("nan")
    loss_mw: float = 0.0
    trips: list = field(default_factory=list)
    lost_load_mw: float = 0.0
    p_from: np.ndarray | None = None      # full-length branch arrays (zeros for dead/lost branches)
    p_to: np.ndarray | None = None
    zone_loss: list | None = None
    vm_full: np.ndarray | None = None
    pv_to_pq: list = field(default_factory=list)
    gen_q: np.ndarray | None = None


class CoupledGrid:
    def __init__(self, net: Network, areas: dict[str, Area], zones: list[list[int]],
                 trip_pct: float = 130.0, trip_delay_s: float = 2.0, enforce_q_lims: bool = False,
                 voltage=None, hvdc: list | None = None, load_exp: tuple | None = None, oel: dict | None = None,
                 gen_protection=None):
        self.live, self.areas, self.trip_pct, self.trip_delay = net.copy(), areas, trip_pct, trip_delay_s
        self.enforce_q_lims, self.voltage, self.hvdc, self.load_exp = enforce_q_lims, voltage, hvdc or [], load_exp
        self._avr_seen: set = set()
        self.oel, self.genprot = oel, gen_protection
        self.qmax0 = net.gen[:, 3].copy()
        self.oel_heat = np.zeros(net.gen.shape[0])
        self.oel_limited: set = set()
        self.names = list(areas)
        self.ix = _idx(net)
        self.zone_of = np.empty(net.n, dtype=int)
        for z, buses in enumerate(zones):
            self.zone_of[buses] = z
        self.pd0, self.qd0 = net.bus[:, PD].copy(), net.bus[:, QD].copy()
        self.gen_zone = np.array([self.zone_of[self.ix[int(g[G_BUS])]] for g in net.gen])
        self.lost = np.zeros(net.n, bool)
        self.overload_t = np.zeros(net.branch.shape[0])
        self.events: list = []
        self.lost_load_total = 0.0
        self.dem_ref = {n: a.demand_mw for n, a in areas.items()}
        self._f = np.array([self.ix[int(b)] for b in net.branch[:, F_BUS]])
        self._t = np.array([self.ix[int(b)] for b in net.branch[:, T_BUS]])
        base = ac_power_flow(net)
        self.base_p_from, self.base_p_to = base.p_from.copy(), base.p_to.copy()
        zl = self._zone_losses(base.p_from + base.p_to)
        for z, n in enumerate(self.names):
            areas[n].loss_mw = zl[z]
        self.boundary = [k for k in range(net.branch.shape[0]) if self.zone_of[self._f[k]] != self.zone_of[self._t[k]]]

    # -- quantities that tie the network to the frequency twin
    def boundary_stiffness(self, za: int, zb: int) -> float:
        tot = 0.0
        for k in self.boundary:
            if self.live.branch[k, BR_STATUS] > 0 and {self.zone_of[self._f[k]], self.zone_of[self._t[k]]} == {za, zb}:
                br = self.live.branch[k]
                tot += self.live.base_mva / (abs(br[BR_X]) * (br[TAP] if br[TAP] != 0 else 1.0))
        return tot

    def boundary_flow(self, p_from, p_to, za: int, zb: int) -> float:
        """Power flowing zone za -> zone zb over the boundary branches (MW)."""
        tot = 0.0
        for k in self.boundary:
            a, b = self.zone_of[self._f[k]], self.zone_of[self._t[k]]
            if (a, b) == (za, zb):
                tot += p_from[k]
            elif (a, b) == (zb, za):
                tot += p_to[k]
        return tot

    def _zone_losses(self, loss_by_branch) -> list[float]:
        out = [0.0] * len(self.names)
        for k, l in enumerate(loss_by_branch):
            out[self.zone_of[self._f[k]]] += float(l)
        return out

    # -- one coupled solve ---------------------------------------------------
    def _assemble(self, scales: dict | None = None, hvdc_p: dict | None = None) -> Network:
        net = self.live.copy()
        for z, n in enumerate(self.names):
            a = self.areas[n]
            if scales and n in scales:
                s = scales[n]
            else:
                s = a.demand_mw / self.dem_ref[n] if a.energized and self.dem_ref[n] > 0 else 0.0
            m = self.zone_of == z
            net.bus[m, PD] = self.pd0[m] * s
            net.bus[m, QD] = self.qd0[m] * s
        for gi in range(net.gen.shape[0]):
            a = self.areas[self.names[self.gen_zone[gi]]]
            g = next((x for x in a.generators if x.name == f"g{gi}"), None)
            on = g is not None and g.online and a.energized and not self.lost[self.ix[int(net.gen[gi, G_BUS])]]
            net.gen[gi, PG] = g.p if on else 0.0
            if not on:
                net.gen[gi, G_STATUS] = 0
        if self.oel:
            for gi in range(net.gen.shape[0]):
                net.gen[gi, 3] = self.qmax0[gi] * (1.0 if gi in self.oel_limited else self.oel.get("ceiling", 1.4))
        for L in self.hvdc:                                    # HVDC converters as controlled injections
            if L.from_bus is None or L.to_bus is None:
                continue
            p = hvdc_p[L.name] if hvdc_p and L.name in hvdc_p else L.p_actual
            fi, ti = self.ix[L.from_bus], self.ix[L.to_bus]
            if self.lost[fi] or self.lost[ti]:
                continue
            imp_f, imp_t = L.injections(p)
            net.bus[fi, PD] -= imp_f
            net.bus[ti, PD] -= imp_t
            recv = ti if p >= 0 else fi
            if L.technology == "VSC":
                net.bus[recv, QD] -= L.q_recv_mvar
            else:
                net.bus[fi, QD] += 0.5 * abs(p); net.bus[ti, QD] += 0.5 * abs(p)
        return net

    def _pf(self, net: Network):
        kw = {"enforce_q_lims": self.enforce_q_lims}
        return ac_power_flow_vdep(net, *self.load_exp, **kw) if self.load_exp else ac_power_flow(net, **kw)

    def preview_loading(self, scales: dict | None = None, hvdc_p: dict | None = None) -> np.ndarray:
        """What-if branch loading % (no side effects, assumes no islanding)."""
        net = self._assemble(scales, hvdc_p)
        r = self._pf(net)
        return np.where(self.live.branch[:, BR_STATUS] > 0, r.loading_pct, np.nan)

    def solve(self, t: float):
        net = self._assemble()
        live_b = np.where(net.branch[:, BR_STATUS] > 0)[0]
        A = coo_matrix((np.ones(len(live_b)), (self._f[live_b], self._t[live_b])), shape=(net.n, net.n))
        _, lab = connected_components(A, directed=False)
        slack = int(np.where(net.bus[:, B_TYPE] == REF)[0][0])
        newly = (lab != lab[slack]) & ~self.lost
        if newly.any():
            self._handle_island(np.where(newly)[0], net, t)
        net.bus[self.lost, PD] = 0.0
        net.bus[self.lost, QD] = 0.0
        keep = np.where(~self.lost)[0]
        bm = ~(self.lost[self._f] | self.lost[self._t])
        try:
            r = self._pf(net.subnetwork(keep))
        except PowerFlowError:
            return CoupledState(t, False, lost_load_mw=self.lost_load_total)
        m = net.branch.shape[0]
        loading = np.full(m, np.nan); pf = np.zeros(m); pt = np.zeros(m)
        loading[bm], pf[bm], pt[bm] = r.loading_pct, r.p_from, r.p_to
        vm_full = np.full(net.n, np.nan); vm_full[keep] = r.vm
        st = CoupledState(t, True, float(r.vm.min()), float(np.nanmax(loading)) if np.isfinite(loading).any() else 0.0,
                          float(r.loss_mw), lost_load_mw=self.lost_load_total, p_from=pf, p_to=pt,
                          zone_loss=self._zone_losses(pf + pt), vm_full=vm_full, pv_to_pq=list(r.pv_to_pq))
        st._loading = loading
        ids = set(int(x) for x in net.bus[keep, B_I])
        gm = np.array([int(g[G_BUS]) in ids for g in net.gen])
        gq = np.full(net.gen.shape[0], np.nan); gq[gm] = r.gen_q_mvar
        st.gen_q = gq
        return st

    def _handle_island(self, buses, net: Network, t: float) -> None:
        lost_ids = set(int(net.bus[b, B_I]) for b in buses)
        for z, n in enumerate(self.names):
            a = self.areas[n]
            zb = [b for b in buses if self.zone_of[b] == z]
            if not zb:
                continue
            load = float(net.bus[zb, PD].sum())
            gen = sum(net.gen[gi, PG] for gi in range(net.gen.shape[0])
                      if int(net.gen[gi, G_BUS]) in lost_ids and net.gen[gi, G_STATUS] > 0 and self.gen_zone[gi] == z)
            self.lost_load_total += load
            self._shed(a, load)
            self._trip(a, gen)
            self.events.append((round(t, 2), "ISLAND", f"{len(zb)} buses of {n} separated: {load:.0f} MW load, {gen:.0f} MW gen lost"))
        self.lost[buses] = True

    @staticmethod
    def _shed(area: Area, mw: float) -> None:
        got = 0.0
        for l in sorted([l for l in area.loads if l.connected], key=lambda x: (-int(x.priority), x.p_mw)):
            if got >= mw - 1e-9:
                break
            l.connected = False
            got += l.p_mw

    @staticmethod
    def _trip(area: Area, mw: float) -> None:
        got = 0.0
        for g in sorted([g for g in area.generators if g.online], key=lambda x: -x.p):
            if got >= mw - 1e-9:
                break
            got += area.trip_generator(g.name)

    def update(self, t: float, dt: float) -> CoupledState:
        st = self.solve(t)
        if not st.converged:
            self.events.append((round(t, 2), "COLLAPSE", "power flow diverged (voltage collapse)"))
            return st
        for b in st.pv_to_pq:
            if b not in self._avr_seen:
                self._avr_seen.add(b)
                self.events.append((round(t, 2), "AVR_LIMIT", f"generator at bus {b} reached its reactive limit; voltage no longer held"))
        if self.oel and st.gen_q is not None:
            K = self.oel.get("k", 12.5)                         # inverse-time: t = K / ((Q/Qmax)^2 - 1) ; 1.5x -> 10 s
            for gi in range(len(self.qmax0)):
                q, qm = st.gen_q[gi], self.qmax0[gi]
                if gi in self.oel_limited or not np.isfinite(q) or qm <= 0:
                    continue
                r = q / qm
                self.oel_heat[gi] = max(0.0, self.oel_heat[gi] + ((r * r - 1.0) * dt if r > 1.0 else -0.2 * dt))
                if self.oel_heat[gi] >= K:
                    self.oel_limited.add(gi)
                    self.events.append((round(t, 2), "OEL_ACTIVE", f"over-excitation limiter ran generator g{gi} back to its continuous Q limit"))
        if self.genprot is not None:
            vm = {}
            for gi in range(len(self.gen_zone)):
                vv = st.vm_full[self.ix[int(self.live.gen[gi, G_BUS])]]
                vm[(self.names[self.gen_zone[gi]], f"g{gi}")] = None if not np.isfinite(vv) else float(vv)
            for an, gn, lost, why in self.genprot.step(t, dt, self.areas, vm):
                self.events.append((round(t, 2), "GEN_TRIP", f"{an}/{gn} ({lost:.0f} MW): {why}"))
        if self.voltage is not None:
            n0 = self.voltage.tap_moves
            self.voltage.step(t, dt, self, st.vm_full)
            if self.voltage.tap_moves > n0:
                self.events.append((round(t, 2), "TAP", "on-load tap changer stepped"))
        for L in self.hvdc:
            if L.to_bus is not None:
                L.regulate_voltage(st.vm_full[self.ix[L.to_bus if L.p_actual >= 0 else L.from_bus]])
        loading, trips = st._loading, []
        for k in range(self.live.branch.shape[0]):
            if self.live.branch[k, BR_STATUS] == 0 or not np.isfinite(loading[k]):
                continue
            if loading[k] > self.trip_pct:
                self.overload_t[k] += dt
                if self.overload_t[k] >= self.trip_delay:
                    self.live.branch[k, BR_STATUS] = 0
                    trips.append(k)
                    self.events.append((round(t, 2), "TRIP", f"line {int(self.live.branch[k, F_BUS])}-{int(self.live.branch[k, T_BUS])} at {loading[k]:.0f}% load"))
            else:
                self.overload_t[k] = max(0.0, self.overload_t[k] - dt)
        if trips:                                        # re-solve with the new topology (handles islanding)
            st2 = self.solve(t)
            if st2.converged:
                st = st2
        st.trips = trips
        for z, n in enumerate(self.names):
            self.areas[n].loss_mw = max(st.zone_loss[z], 0.0)
        return st


@dataclass
class CoupledSimulation:
    msys: MultiAreaSystem
    grid: CoupledGrid
    ties: list = field(default_factory=list)      # [(ACTie, zone_a_idx, zone_b_idx)]
    couple_every_s: float = 0.5
    guards: list = field(default_factory=list)    # objects with .step(t, sim, state)
    pre_hooks: list = field(default_factory=list) # callables(t, sim) run before every micro-step

    def __post_init__(self) -> None:
        self._t = 0.0
        self._next_c = self.couple_every_s
        self._events: list = []
        keys = ["t", "min_vm", "max_loading", "loss_mw", "tie_flow", "pf_boundary_flow"] + [f"f:{n}" for n in self.msys.areas] \
            + [f"demand:{n}" for n in self.msys.areas] + [f"nominal:{n}" for n in self.msys.areas]
        self._h = {k: [] for k in keys}
        self._loading_rows: list = []
        self._tie_rows: list = []
        self._pf_rows: list = []
        self.last_state: CoupledState | None = None

    def add_zone_tie(self, za: int, zb: int) -> None:
        T = self.grid.boundary_stiffness(za, zb)
        flow = self.grid.boundary_flow(self.grid.base_p_from, self.grid.base_p_to, za, zb)
        tie = self.msys.add_tie(self.grid.names[za], self.grid.names[zb], T, flow)
        self.ties.append((tie, za, zb))

    def schedule(self, t: float, fn) -> None:
        self._events.append((t, fn))
        self._events.sort(key=lambda e: e[0])

    @property
    def t(self) -> float:
        return self._t

    def advance(self, duration_s: float, dt: float = 0.02, agents: list | None = None) -> None:
        h, t_end = self._h, self._t + duration_s
        while self._t < t_end - 1e-9:
            while self._events and self._events[0][0] <= self._t + 1e-9:
                self._events.pop(0)[1](self)
            for hk in self.pre_hooks:
                hk(self._t, self)
            for ag in agents or []:
                ag.step(dt)
            self.msys.step(dt)
            self._t += dt
            if self._t >= self._next_c - 1e-9:
                self._next_c += self.couple_every_s
                st = self.grid.update(self._t, self.couple_every_s)
                self.last_state = st
                h["t"].append(self._t)
                for n, a in self.msys.areas.items():
                    h[f"f:{n}"].append(a.f)
                    h[f"demand:{n}"].append(a.demand_mw)
                    h[f"nominal:{n}"].append(a.nominal_load_mw)
                h["min_vm"].append(st.min_vm); h["max_loading"].append(st.max_loading); h["loss_mw"].append(st.loss_mw)
                tie, za, zb = self.ties[0] if self.ties else (None, 0, 1)
                h["tie_flow"].append(tie.flow_mw if tie else 0.0)
                h["pf_boundary_flow"].append(self.grid.boundary_flow(st.p_from, st.p_to, za, zb) if st.converged else float("nan"))
                self._tie_rows.append([tt.flow_mw for tt, _, _ in self.ties])
                self._pf_rows.append([self.grid.boundary_flow(st.p_from, st.p_to, za_, zb_) if st.converged else float("nan") for _, za_, zb_ in self.ties])
                self._loading_rows.append(st._loading.copy() if st.converged else np.full(self.grid.live.branch.shape[0], np.nan))
                for tie, za, zb in self.ties:             # network topology changes -> tie stiffness changes
                    T = self.grid.boundary_stiffness(za, zb)
                    tie.stiffness_mw_rad = max(T, 1e-6)
                    tie.in_service = T > 1e-6
                for g in self.guards:
                    g.step(self._t, self, st)

    def results(self) -> dict:
        out = {k: np.array(v) for k, v in self._h.items()}
        out["loading"] = np.array(self._loading_rows)
        out["tie_flows"] = np.array(self._tie_rows)
        out["pf_boundary_flows"] = np.array(self._pf_rows)        # network-solve flow across every zone pair, same columns as tie_flows
        out["events"] = list(self.grid.events)
        out["lost_load_mw"] = self.grid.lost_load_total
        return out

    def run(self, duration_s: float, dt: float = 0.02, events: list | None = None, agents: list | None = None) -> dict:
        for t, fn in events or []:
            self.schedule(t, fn)
        self.advance(duration_s, dt, agents)
        return self.results()
