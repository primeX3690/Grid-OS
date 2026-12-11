"""Layer 1 — MTDC with DC-capacitor dynamics (electromechanical-timescale, 1 ms - 1 s), on top of the quasi-steady `MTDCNetwork`.

State (per unit; Vdc base 1.0, P base `p_base_mw`, time in seconds):
  V_n      DC node voltage, capacitor:   C_n dV_n/dt = i_inj,n - sum_cables I_nm            C_n = 2 Hc_n / V^2  (Hc = capacitor energy / S_base, 20-60 ms)
  I_nm     cable current:               L_nm dI_nm/dt = V_n - V_m - R_nm I_nm              (set L = 0 for an algebraic cable; default tau = L/R = 10 ms)
  p_n      converter DC power (current-loop lag):  tau_i dp_n/dt = p*_n - p_n               tau_i = 3-5 ms;  injected current = p_n / V_n  (a constant-power
                                                                                           terminal is a negative incremental resistance: this is the instability mechanism)
  x_n      VDC-terminal PI integrator   p* = kp (Vref - V) + x,  dx/dt = ki (Vref - V)     (anti-windup when the terminal is at its rating)
Terminal modes (as `DCTerminal`): P (ordered power + optional AC frequency support), DROOP (p* = P0 + kd (Vref - V)), VDC (PI slack).
Saturation: |p*| is clipped to the terminal rating, so a DROOP/VDC terminal at its limit behaves as a constant-power terminal — exactly what the
quasi-steady solver does with `pinned`; the steady state of this model is checked against `MTDCNetwork.solve` in tests.
DC protection (per node): V > v_ov_trip for t_ov or V < v_uv_trip for t_uv trips (blocks) the terminal; blocking a terminal removes its injection
(the capacitor keeps its charge and discharges into the cables).
Integration: stiff implicit solver (scipy Radau) per exchange step, state persisted. RMS-level: no converter switching, no DC breakers/fault current;
parameters illustrative; AC side as in `MTDCController` (area import = -P_ac of the area's terminals).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .hvdc_multi import DCTerminal, MTDCNetwork


@dataclass
class DCDyn:
    hc_s: float = 0.04                 # capacitor energy constant per terminal node (s, on the terminal's own rating / p_base is folded into C below)
    tau_i_s: float = 0.004             # converter current-loop lag
    cable_tau_s: float = 0.010         # L/R of every cable (0 -> algebraic cable)
    vdc_kp: float = 20.0               # pu P per pu V
    vdc_ti_s: float = 0.05             # integral time of the slack controller
    v_ov_trip: float = 1.25
    t_ov_s: float = 0.02
    v_uv_trip: float = 0.70
    t_uv_s: float = 0.02


class MTDCDynamics:
    def __init__(self, net: MTDCNetwork, dyn: DCDyn | None = None, init_orders: dict | None = None):
        self.net, self.dyn = net, dyn or DCDyn()
        self.names = list(net.terminals)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.nn, self.nc = len(self.names), len(net.cables)
        self.orders = {n: (init_orders or {}).get(n, t.p_order_mw) for n, t in net.terminals.items()}
        self.t = 0.0
        self.log: list = []
        self.blocked: set = set()
        self._ov_t = np.zeros(self.nn)
        self._uv_t = np.zeros(self.nn)
        self.hist: dict = {"t": [], "V": [], "P": [], "I": []}
        net.solve(self.orders)                                  # start from the quasi-steady solution so there is no artificial initial transient
        V0 = np.array([net.v.get(n, 1.0) for n in self.names])
        p0 = np.array([net.terminals[n].p_dc_mw / net.p_base_mw if n in net.v else 0.0 for n in self.names])
        I0 = np.array([c.flow_mw / net.p_base_mw / net.v[c.a] if (c.in_service and c.a in net.v) else 0.0 for c in net.cables])
        x0 = np.zeros(self.nn)
        for n in self.names:
            t = net.terminals[n]
            if t.mode == "VDC":
                x0[self.idx[n]] = p0[self.idx[n]]                  # PI integrator carries the steady power (V = Vref)
        self.state = np.concatenate([V0, I0, p0, x0])
        self._C = np.array([2 * self.dyn.hc_s * max(net.terminals[n].rating_mw, 1.0) / net.p_base_mw for n in self.names])   # pu: C = 2 Hc S_term/Sbase / V^2
        self._cable_on = np.array([c.in_service for c in net.cables], bool)

    # ---- model ---------------------------------------------------------------------------------------------
    def _unpack(self, y):
        n, c = self.nn, self.nc
        return y[:n], y[n:n + c], y[n + c:2 * n + c], y[2 * n + c:]

    def _rhs(self, t, y):
        d, net = self.dyn, self.net
        V, I, p, x = self._unpack(y)
        dV, dI, dp, dx = np.zeros(self.nn), np.zeros(self.nc), np.zeros(self.nn), np.zeros(self.nn)
        inj = p / np.maximum(V, 0.05)
        for k, c in enumerate(net.cables):
            if not self._cable_on[k]:
                continue
            i, j = self.idx[c.a], self.idx[c.b]
            if d.cable_tau_s > 0:
                dI[k] = (V[i] - V[j] - c.r_pu * I[k]) / (c.r_pu * d.cable_tau_s)
            else:                                               # algebraic: use the steady relation (handled as a stiff fast pole)
                dI[k] = ((V[i] - V[j]) / c.r_pu - I[k]) / 1e-4
            inj[i] -= I[k]
            inj[j] += I[k]
        for n in self.names:
            k = self.idx[n]
            t_ = net.terminals[n]
            dV[k] = inj[k] / self._C[k]
            if V[k] <= 0.0 and dV[k] < 0.0:
                dV[k] = 0.0                                     # a DC capacitor cannot go negative (free-wheel diodes)
            if (not t_.in_service) or n in self.blocked:
                dp[k] = -p[k] / 1e-3                            # converter blocked: power collapses with a 1 ms lag (no energy delivered)
                continue
            rate = t_.rating_mw / net.p_base_mw
            if t_.mode == "P":
                tgt = self.orders[n] / net.p_base_mw
            elif t_.mode == "DROOP":
                tgt = self.orders[n] / net.p_base_mw + t_.droop_mw_per_pu / net.p_base_mw * (t_.v_ref - V[k])
            else:                                               # VDC slack: PI
                tgt = d.vdc_kp * (t_.v_ref - V[k]) + x[k]
                over = (abs(tgt) > rate) and (np.sign(tgt) * (t_.v_ref - V[k]) > 0)
                dx[k] = 0.0 if over else d.vdc_kp / d.vdc_ti_s * (t_.v_ref - V[k])
            tgt = max(-rate, min(rate, tgt))
            dp[k] = (tgt - p[k]) / d.tau_i_s
        # node KCL: inj above already holds converter current minus cable currents
        return np.concatenate([dV, dI, dp, dx])

    # ---- protection ------------------------------------------------------------------------------------------
    def _protect_sample(self, V: np.ndarray, t: float, dt: float) -> None:
        d = self.dyn
        for n in self.names:
            k = self.idx[n]
            if n in self.blocked or not self.net.terminals[n].in_service:
                continue
            self._ov_t[k] = self._ov_t[k] + dt if V[k] > d.v_ov_trip else 0.0
            self._uv_t[k] = self._uv_t[k] + dt if V[k] < d.v_uv_trip else 0.0
            if self._ov_t[k] >= d.t_ov_s or self._uv_t[k] >= d.t_uv_s:
                self.blocked.add(n)
                kind = "DC_OVERVOLTAGE" if self._ov_t[k] >= d.t_ov_s else "DC_UNDERVOLTAGE"
                self.log.append((round(float(t), 4), kind, f"{n} blocked at V={V[k]:.3f} pu"))

    # ---- stepping --------------------------------------------------------------------------------------------
    def advance(self, dt: float, orders: dict | None = None, record_every: float = 0.001) -> None:
        if orders:
            self.orders.update(orders)
        n_sub = max(1, int(np.ceil(dt / 0.005)))
        h = dt / n_sub
        for _ in range(n_sub):
            t_eval = np.linspace(0.0, h, max(1, int(round(h / min(record_every, h)))) + 1)
            sol = solve_ivp(self._rhs, (0.0, h), self.state, method="Radau", t_eval=t_eval, rtol=1e-6, atol=1e-8, max_step=h)
            if not sol.success:
                raise RuntimeError(f"MTDC dynamics failed: {sol.message}")
            for j in range(1, len(sol.t)):
                self._protect_sample(sol.y[:self.nn, j], self.t + sol.t[j], sol.t[j] - sol.t[j - 1])
                self.hist["t"].append(self.t + sol.t[j])
                self.hist["V"].append(sol.y[:self.nn, j].copy())
                self.hist["P"].append(sol.y[self.nn + self.nc:2 * self.nn + self.nc, j] * self.net.p_base_mw)
                self.hist["I"].append(sol.y[self.nn:self.nn + self.nc, j].copy())
            self.state = sol.y[:, -1].copy()
            self.t += h

    def run(self, t_end: float, events: list | None = None, step: float = 0.01) -> dict:
        """events: [(t, fn(model))] — fn may call trip_terminal / trip_cable / set_order."""
        ev = sorted(events or [], key=lambda e: e[0])
        while self.t < t_end - 1e-12:
            while ev and ev[0][0] <= self.t + 1e-12:
                ev.pop(0)[1](self)
            nxt = min([e[0] for e in ev] + [t_end])
            self.advance(min(step, nxt - self.t) if nxt > self.t else step)
        return self.result()

    # ---- disturbances ----------------------------------------------------------------------------------------
    def set_order(self, name: str, p_mw: float) -> None:
        self.orders[name] = p_mw

    def trip_terminal(self, name: str) -> None:
        self.net.terminals[name].in_service = False
        self.log.append((round(self.t, 4), "TERMINAL_TRIP", name))

    def trip_cable(self, a: str, b: str) -> None:
        for k, c in enumerate(self.net.cables):
            if {c.a, c.b} == {a, b} and self._cable_on[k]:
                self._cable_on[k] = False
                c.in_service = False
                self.state[self.nn + k] = 0.0
                self.log.append((round(self.t, 4), "CABLE_TRIP", f"{a}-{b}"))
                return
        raise KeyError((a, b))

    # ---- readout ---------------------------------------------------------------------------------------------
    @property
    def v(self) -> dict:
        return {n: float(self.state[self.idx[n]]) for n in self.names}

    @property
    def p_mw(self) -> dict:
        off = self.nn + self.nc
        return {n: float(self.state[off + self.idx[n]] * self.net.p_base_mw) for n in self.names}

    def result(self) -> dict:
        t = np.array(self.hist["t"])
        V = np.array(self.hist["V"])
        P = np.array(self.hist["P"])
        return {"t": t, "V": V, "P": P, "names": self.names, "log": list(self.log), "blocked": sorted(self.blocked),
                "v_max": {n: float(V[:, k].max()) for n, k in self.idx.items()} if len(t) else {},
                "v_min": {n: float(V[:, k].min()) for n, k in self.idx.items()} if len(t) else {}}

    def settle_time(self, t_event: float, tol: float = 0.01) -> float | None:
        """First time after t_event at which every node voltage stays within tol of its final value."""
        r = self.result()
        t, V = r["t"], r["V"]
        if not len(t):
            return None
        fin = V[-1]
        bad = np.where((np.abs(V - fin) > tol).any(axis=1) & (t > t_event))[0]
        return None if len(bad) == 0 else float(t[bad[-1]] - t_event) if t[bad[-1]] < t[-1] else None

    def quasi_steady(self) -> dict:
        """The algebraic solution for the current topology/orders — what the dynamics should converge to."""
        net = MTDCNetwork({n: DCTerminal(**{k: getattr(t, k) for k in ("name", "area", "rating_mw", "mode", "p_order_mw", "droop_mw_per_pu", "v_ref", "loss_fixed_mw", "loss_frac", "in_service")})
                           for n, t in self.net.terminals.items()}, [type(c)(c.a, c.b, c.r_pu, c.in_service) for c in self.net.cables], self.net.p_base_mw)
        net.solve({n: (self.orders[n] if n not in self.blocked else 0.0) for n in self.names})
        return {"v": dict(net.v), "p_dc_mw": {n: t.p_dc_mw for n, t in net.terminals.items()}}


@dataclass
class MTDCDynController:
    """Drop-in for `MTDCController` on `MultiAreaSystem.hvdc`: AC frequency support shifts the order; the DC capacitor model is integrated each step."""
    model: MTDCDynamics
    enabled: bool = True
    events: list = field(default_factory=list)

    def step(self, msys, dt: float) -> None:
        orders = {}
        for n, t in self.model.net.terminals.items():
            if not t.in_service:
                continue
            a = msys.areas[t.area]
            df = (a.f - a.f_nom) / a.f_nom if a.energized else 0.0
            tgt = t.p_order_mw + (t.freq_gain_mw_per_pu * df if self.enabled else 0.0)
            orders[n] = max(-t.rating_mw, min(t.rating_mw, tgt))
        nlog = len(self.model.log)
        self.model.advance(dt, orders, record_every=dt)
        for e in self.model.log[nlog:]:
            self.events.append((round(msys.t, 2), *e[1:]))
        contrib: dict = {}
        for n, t in self.model.net.terminals.items():
            a = msys.areas[t.area]
            p_dc = self.model.p_mw[n]
            p_ac = t.ac_from_dc(p_dc) if t.in_service and n not in self.model.blocked else 0.0
            contrib[t.area] = contrib.get(t.area, 0.0) + (-p_ac if a.energized else 0.0)
        msys.hvdc_import_mw = contrib


# ---------------------------------------------------------------- EU pack: HVDC emulated inertia (energy-bounded)
def hvdc_inertia_emulation(rocof_hz_s: float, f0: float, s_link_mva: float, h_emul_s: float, p_margin_mw: float, c_dc_f: float = 0.0, v_dc_kv: float = 640.0,
                           dv_allow_frac: float = 0.05, duration_s: float = 0.5) -> dict:
    """Power an HVDC converter can contribute as emulated inertia: dP = -2 H S (df/dt)/f0, clipped to the headroom ``p_margin_mw``. Energy over ``duration_s`` must come from the
    DC-link capacitance (or the remote AC grid via the DC-voltage controller); with ``c_dc_f`` > 0 the cap-only energy 0.5*C*(V^2 - (V(1-dv))^2) is compared."""
    dp = float(np.clip(-2.0 * h_emul_s * s_link_mva * rocof_hz_s / f0, -p_margin_mw, p_margin_mw))
    e_need = abs(dp) * duration_s                                            # MJ
    e_cap = 0.5 * c_dc_f * ((v_dc_kv * 1e3) ** 2 - (v_dc_kv * 1e3 * (1 - dv_allow_frac)) ** 2) / 1e6 if c_dc_f > 0 else float("inf")
    return {"dp_mw": dp, "energy_mj": e_need, "cap_energy_mj": e_cap, "cap_only_ok": bool(e_need <= e_cap), "saturated": bool(abs(dp) >= p_margin_mw - 1e-9)}
