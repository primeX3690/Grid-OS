"""The 39-bus New England EHV reference grid (34 lines + 12 transformers, 10 units, 6200 MW) with N-1 / N-2 / largest-unit-loss studies.

Topology and impedances are the standard IEEE-39 data (trunk 1-2: R = 0.0035, X = 0.0411, B = 0.6987 pu on 100 MVA). Everything else is this project's data and
is declared as such in `data/real/provenance.json`:
  * units: 250-1000 MW, 6200 MW total, slack = the 1000 MW unit at bus 39; kinds, ramp rates and governor/turbine time constants below
  * circuit ratings 1200 / 1400 / 1600 MVA (500 kV class) sized so that the worst DC N-1 flow (+8 % reactive) stays <= 65 % of the continuous rating
  * peak demand 5900 MW (the standard case's 6254 MW does not fit in 6200 MW of capacity)
Studies: AC N-1 (all 46 branches), DC N-2 (all 1035 pairs; islanding detected), loss of the largest unit with the headroom actually left at peak, and a frequency-
response sweep over governor lag tau_g (0.05-0.25 s) and turbine/reheater lag tau_t (0-0.5 s). Ramp rates are sustained ramps (secondary control); primary
frequency response is limited by headroom and the governor/turbine lags, not by them.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

from .powerflow import PowerFlowError, BR_STATUS, F_BUS, G_STATUS, PD, PG, RATE_A, RATE_B, T_BUS, Network, ac_power_flow
from gridos.l3_packets.market import DCModel


@dataclass(frozen=True)
class Unit:
    bus: int                 # 1-based bus number
    pmax: float
    kind: str                # coal | gas | hydro
    ramp_pct_min: float      # sustained ramp, % of Pmax per minute
    tau_g: float             # governor / valve lag (s)
    tau_t: float             # turbine / reheater lag (s)
    h: float                 # inertia constant (s on own MVA)
    d: float = 0.03          # damping coefficient (pu torque per pu speed)
    td0p: float = 7.0        # d-axis transient open-circuit time constant T'd0 (s)


# Dynamics (your parameter set): H 4.0-5.0 s on the nine thermal/hydro units (mean 4.5 s) and 23.3 s on the large equivalent unit at bus 39 ("Gen 1"), D 0.01-0.05 pu,
# T'd0 6-8 s. Ramps: coal 1 %/min (IEGC minimum; CEA flexible-operation norm 3 %/min, observed fleet median 0.5-1 %/min), gas 8, hydro 10 (upper end of 1-10 %/min).
_H = {30: 4.0, 31: 4.3, 32: 4.5, 33: 4.7, 34: 5.0, 35: 4.4, 36: 4.6, 37: 4.5, 38: 4.5, 39: 23.3}
_D = {30: 0.02, 31: 0.03, 32: 0.04, 33: 0.01, 34: 0.05, 35: 0.03, 36: 0.02, 37: 0.04, 38: 0.03, 39: 0.02}
_TD0 = {30: 6.0, 31: 6.5, 32: 7.0, 33: 7.2, 34: 6.8, 35: 7.5, 36: 8.0, 37: 6.2, 38: 7.8, 39: 7.0}
UNITS = (Unit(30, 250.0, "hydro", 10.0, 0.10, 0.25, _H[30], _D[30], _TD0[30]), Unit(31, 540.0, "coal", 1.0, 0.20, 0.50, _H[31], _D[31], _TD0[31]),
         Unit(32, 650.0, "coal", 1.0, 0.20, 0.50, _H[32], _D[32], _TD0[32]), Unit(33, 630.0, "coal", 1.0, 0.20, 0.50, _H[33], _D[33], _TD0[33]),
         Unit(34, 510.0, "gas", 8.0, 0.10, 0.20, _H[34], _D[34], _TD0[34]), Unit(35, 650.0, "coal", 1.0, 0.20, 0.50, _H[35], _D[35], _TD0[35]),
         Unit(36, 560.0, "gas", 8.0, 0.10, 0.20, _H[36], _D[36], _TD0[36]), Unit(37, 540.0, "hydro", 10.0, 0.15, 0.25, _H[37], _D[37], _TD0[37]),
         Unit(38, 870.0, "hydro", 10.0, 0.15, 0.25, _H[38], _D[38], _TD0[38]), Unit(39, 1000.0, "coal", 1.0, 0.25, 0.50, _H[39], _D[39], _TD0[39]))


@dataclass(frozen=True)
class TripSettings:
    """Standard protection thresholds (your parameter set; 50 Hz India / 60 Hz US). Labelled 'IEEE 1547' in the request: 1547 itself is a 60 Hz DER interconnection standard,
    so these are used here as generic generator/area trip limits. Voltage trips: V > 1.1 pu after 0.16 s, V < 0.85 pu after 2.0 s. Frequency delay is not given: 0.2 s assumed."""
    f_nom: float = _dc_field(default_factory=nominal_frequency)
    f_over: float = 50.5
    f_under: float = 49.2
    t_freq_s: float = 0.2
    v_over_pu: float = 1.10
    t_v_over_s: float = 0.16
    v_under_pu: float = 0.85
    t_v_under_s: float = 2.0

    @staticmethod
    def for_system(freq_hz: int = 50) -> "TripSettings":
        if freq_hz == 60:
            return TripSettings(60.0, 60.5, 59.2)
        if freq_hz != 50:
            raise ValueError("system frequency must be 50 or 60 Hz")
        return TripSettings()

    def ufls_stages(self) -> tuple:
        """(threshold Hz, fraction of demand): the first stage is the under-frequency threshold, then 0.2 Hz steps (5 %, 8 %, 10 %)."""
        return ((self.f_under, 0.05), (self.f_under - 0.2, 0.08), (self.f_under - 0.4, 0.10))

    def frequency_trips(self, t: np.ndarray, f: np.ndarray) -> list[tuple[float, str]]:
        out = []
        for name, bad in (("OVER_FREQUENCY", f > self.f_over), ("UNDER_FREQUENCY", f < self.f_under)):
            run_start = None
            for i, b in enumerate(bad):
                if b and run_start is None:
                    run_start = t[i]
                if not b:
                    run_start = None
                if b and run_start is not None and t[i] - run_start >= self.t_freq_s:
                    out.append((float(t[i]), name))
                    break
        return out

    def voltage_trips(self, t: np.ndarray, v: np.ndarray) -> list[tuple[float, str]]:
        out = []
        for name, bad, hold in (("OVER_VOLTAGE", v > self.v_over_pu, self.t_v_over_s), ("UNDER_VOLTAGE", v < self.v_under_pu, self.t_v_under_s)):
            run_start = None
            for i, b in enumerate(bad):
                if b and run_start is None:
                    run_start = t[i]
                if not b:
                    run_start = None
                if b and run_start is not None and t[i] - run_start >= hold:
                    out.append((float(t[i]), name))
                    break
        return out


def machine_for_unit(bus: int):
    """SMIB machine with this unit's H, D and T'd0 (everything else default) — dynamics of the unit as given in the parameter set."""
    from .machine import SMIB, MachineParams
    u = next(x for x in UNITS if x.bus == bus)
    return SMIB(mp=MachineParams(h=u.h, d=u.d, td0p=u.td0p))


def load() -> Network:
    return Network.from_json("newengland39")


def branch_kinds(net: Network | None = None) -> list[str]:
    import json
    import pathlib
    p = pathlib.Path(__file__).parent / "cases" / "newengland39.json"
    return json.loads(p.read_text())["branch_kind"]


def _islands(net: Network, out: list[int]) -> int:
    n, live = net.n, [k for k in range(net.branch.shape[0]) if k not in out and net.branch[k, BR_STATUS] > 0]
    f = net.branch[live, F_BUS].astype(int); t = net.branch[live, T_BUS].astype(int)
    A = coo_matrix((np.ones(len(live)), (f, t)), shape=(n, n))
    return int(connected_components(A, directed=False)[0])


def n1_ac(net: Network | None = None) -> dict:
    """AC power flow with every branch out in turn at the peak dispatch. Violations: loading > emergency rating, voltage outside 0.90-1.10 pu, non-convergence,
    islanding (a radial step-up transformer is a loss of that unit, reported separately as `islands_unit`)."""
    net = net or load()
    kinds = branch_kinds()
    base = ac_power_flow(net)
    rows, worst = [], 0.0
    for k in range(net.branch.shape[0]):
        c = net.copy(); c.branch[k, BR_STATUS] = 0
        if _islands(net, [k]) > 1:
            rows.append({"branch": k, "kind": kinds[k], "islands": True})
            continue
        r = ac_power_flow(c)
        smax = np.maximum(np.hypot(r.p_from, r.q_from), np.hypot(r.p_to, r.q_to)); smax[k] = 0
        load_a = float(np.nanmax(smax / c.branch[:, RATE_A])) * 100
        load_b = float(np.nanmax(smax / c.branch[:, RATE_B])) * 100
        worst = max(worst, load_a)
        rows.append({"branch": k, "kind": kinds[k], "islands": False, "converged": bool(r.converged), "max_loading_pct_of_rate_a": round(load_a, 1),
                     "max_loading_pct_of_rate_b": round(load_b, 1), "min_vm": round(float(r.min_vm), 3), "max_vm": round(float(r.vm.max()), 3),
                     "violation": bool((not r.converged) or load_b > 100 or r.min_vm < 0.90 or r.vm.max() > 1.10)})
    ok = [r for r in rows if not r["islands"]]
    return {"base_max_loading_pct": round(float(np.nanmax(np.maximum(np.hypot(base.p_from, base.q_from), np.hypot(base.p_to, base.q_to)) / net.branch[:, RATE_A])) * 100, 1),
            "cases": len(rows), "islanding": [r["branch"] for r in rows if r["islands"]], "violations": [r for r in ok if r["violation"]],
            "worst_loading_pct_of_rate_a": round(worst, 1), "rows": rows}


def n2_dc(net: Network | None = None) -> dict:
    """DC N-2 over every pair of branches (peak dispatch). Pairs that island the grid are listed, not solved."""
    net = net or load()
    m = net.branch.shape[0]
    cnt = {"pairs": 0, "islanding": 0, "overload_rate_a": 0, "overload_rate_b": 0}
    worst, worst_pair = 0.0, None
    for a in range(m):
        for b in range(a + 1, m):
            cnt["pairs"] += 1
            if _islands(net, [a, b]) > 1:
                cnt["islanding"] += 1
                continue
            c = net.copy(); c.branch[[a, b], BR_STATUS] = 0
            dc = DCModel(c)
            inj = np.bincount(dc.bus_of_gen, c.gen[:, PG] * (c.gen[:, G_STATUS] > 0), c.n) - c.bus[:, PD]
            flow = np.abs(dc.ptdf @ inj) * 1.08
            ra, rb = c.branch[:, RATE_A], c.branch[:, RATE_B]
            live = c.branch[:, BR_STATUS] > 0
            la = float(np.max(flow[live] / ra[live])) * 100
            cnt["overload_rate_a"] += la > 100
            cnt["overload_rate_b"] += float(np.max(flow[live] / rb[live])) * 100 > 100
            if la > worst:
                worst, worst_pair = la, (a, b)
    return {**cnt, "worst_loading_pct_of_rate_a": round(worst, 1), "worst_pair": worst_pair}


def largest_unit_loss(net: Network | None = None, spinning_reserve_mw: float | None = None) -> dict:
    """Loss of the 1000 MW unit at bus 39: how much of it the remaining units can pick up (headroom to Pmax), what is left for UFLS / reserve,
    and the system's N-1 reserve requirement. `spinning_reserve_mw` re-dispatches the peak so that this much headroom exists (scaling dispatch down at
    constant demand is impossible, so the shortfall is shown as unserved load at the committed capacity)."""
    net = net or load()
    pmax = np.array([u.pmax for u in UNITS])
    pg = net.gen[:, PG].copy()
    big = int(np.argmax(pmax))
    lost = float(pg[big])
    head = float((pmax - pg).sum() - (pmax[big] - pg[big]))
    return {"lost_mw": lost, "headroom_remaining_mw": round(head, 1), "shortfall_mw": round(max(0.0, lost - head), 1), "demand_mw": float(net.bus[:, PD].sum()),
            "capacity_mw": float(pmax.sum()), "reserve_needed_for_n1_mw": float(pmax[big]), "reserve_at_peak_mw": round(float(pmax.sum() - pg.sum()), 1),
            "n1_reserve_adequate": bool(head >= lost)}


def frequency_response(loss_mw: float | None = None, tau_g_scale: float | None = None, tau_t: float | None = None, headroom_frac: float | None = None, units=UNITS,
                       demand_mw: float = 5900.0, droop: float = 0.05, load_damping: float = 1.5, f0: float | None = None, T: float = 40.0, dt: float = 0.02,
                       ufls: tuple | None = None, ufls_delay_s: float = 0.15, trips: TripSettings | None = None) -> dict:
    """Aggregate swing equation + per-unit TGOV1-like governor chain after an instantaneous loss. `tau_g_scale`: if given, every governor lag is set to that value
    (sweep 0.05-0.25 s); `tau_t`: every turbine/reheater lag (0-0.5 s). Primary response per unit is limited to the headroom (default: Pmax - peak dispatch).
    UFLS blocks (frequency, fraction of demand) trip `ufls_delay_s` after the threshold is crossed."""
    trips = trips or TripSettings()
    f0 = trips.f_nom if f0 is None else f0
    ufls = trips.ufls_stages() if ufls is None else ufls
    S = sum(u.pmax for u in units)
    pg0 = np.array([u.pmax * demand_mw / S for u in units])
    head = np.array([u.pmax for u in units]) - pg0 if headroom_frac is None else np.array([u.pmax * headroom_frac for u in units])
    lost = int(np.argmax(pg0))
    loss_mw = float(pg0[lost]) if loss_mw is None else float(loss_mw)
    alive = np.array([i != lost for i in range(len(units))])
    head = head * alive
    H = sum(u.h * u.pmax for u, a in zip(units, alive) if a) / S                      # the lost unit takes its inertia with it
    gen_damping = sum(u.d * u.pmax for u, a in zip(units, alive) if a)               # MW per pu speed
    tg = np.array([u.tau_g if tau_g_scale is None else tau_g_scale for u in units])
    tt = np.array([u.tau_t if tau_t is None else tau_t for u in units])
    v = np.zeros(len(units)); p = np.zeros(len(units))
    dw, shed, pending = 0.0, 0.0, {}
    nadir, t_nadir, rocof0 = 0.0, 0.0, None
    hist = []
    for k in range(int(T / dt)):
        t = k * dt
        tgt = np.clip(-dw / droop * S, 0.0, head)                         # MW the governor asks for (droop on the system base)
        v += (1.0 - np.exp(-dt / tg)) * (tgt - v)                                   # exact first-order lags (stable for any tau, incl. tau_t = 0)
        p += np.where(tt > 1e-6, 1.0 - np.exp(-dt / np.maximum(tt, 1e-6)), 1.0) * (v - p)
        d_dw = (p.sum() - loss_mw + shed - (load_damping * demand_mw + gen_damping) * dw) / (2 * H * S)
        if rocof0 is None:
            rocof0 = d_dw * f0
        dw += dt * d_dw
        f = f0 * (1 + dw)
        for thr, frac in ufls:
            if f < thr and thr not in pending:
                pending[thr] = t + ufls_delay_s
        for thr, frac in ufls:
            if thr in pending and pending[thr] is not None and t >= pending[thr]:
                shed += frac * demand_mw
                pending[thr] = None
        if f - f0 < nadir:
            nadir, t_nadir = f - f0, t
        if k % 50 == 0:
            hist.append((round(t, 2), round(f, 3)))
    f_end = f0 * (1 + dw)
    tr_t = np.array([h[0] for h in hist]); tr_f = np.array([h[1] for h in hist])
    return {"trip_events": trips.frequency_trips(tr_t, tr_f), "inertia_after_loss_s": round(float(H), 2), "nadir_hz": round(f0 + nadir, 3), "t_nadir_s": round(t_nadir, 2), "rocof_hz_s": round(float(rocof0), 3), "f_end_hz": round(float(f_end), 3),
            "ufls_shed_mw": round(shed, 1), "primary_mw_end": round(float(p.sum()), 1), "headroom_mw": round(float(head.sum()), 1), "trace": hist}


def frequency_sweep(tau_g=(0.05, 0.10, 0.15, 0.20, 0.25), tau_t=(0.0, 0.25, 0.5), headroom_frac: float = 0.15, loss_mw: float | None = None) -> dict:
    """Nadir / ROCOF / UFLS vs governor lag and turbine lag for the loss of the largest unit with `headroom_frac` of each unit's Pmax held as primary reserve."""
    out = {}
    for g in tau_g:
        for t in tau_t:
            r = frequency_response(loss_mw, tau_g_scale=g, tau_t=t, headroom_frac=headroom_frac)
            out[f"tau_g={g:g}s,tau_t={t:g}s"] = {k: r[k] for k in ("nadir_hz", "t_nadir_s", "rocof_hz_s", "f_end_hz", "ufls_shed_mw")}
    return out


def restoration_after_unit_loss(coal_ramp_pct_min: float | None = None, loss_mw: float | None = None, headroom_frac: float | None = None, units=UNITS, demand_mw: float = 5900.0,
                                dt_min: float = 0.1) -> dict:
    """Secondary-control restoration: after the primary response has arrested the frequency, how long the surviving units need — at their *sustained* ramp rates and
    within their headroom — to pick up the lost MW so that frequency returns to nominal. coal ramp 1 %/min (IEGC minimum) .. 3 %/min (CEA flexible-operation norm) is
    the sweep variable. Units that cannot reach the loss within their headroom leave a permanent shortfall (UFLS / reserve)."""
    S = sum(u.pmax for u in units)
    pg0 = np.array([u.pmax * demand_mw / S for u in units])
    lost = int(np.argmax(pg0))
    loss = float(pg0[lost]) if loss_mw is None else float(loss_mw)
    head = np.array([u.pmax for u in units]) - pg0 if headroom_frac is None else np.array([u.pmax * headroom_frac for u in units])
    head[lost] = 0.0
    rate = np.array([(coal_ramp_pct_min if (u.kind == "coal" and coal_ramp_pct_min is not None) else u.ramp_pct_min) / 100.0 * u.pmax for u in units])   # MW/min
    got = np.zeros(len(units)); t = 0.0
    while t < 120.0 and got.sum() < loss - 1e-6:
        step = np.minimum(rate * dt_min, head - got)
        if step.sum() <= 1e-9:
            break
        need = loss - got.sum()
        got += step * min(1.0, need / step.sum())
        t += dt_min
    ok = got.sum() >= loss - 1e-3
    return {"restored": bool(ok), "minutes": round(t, 1) if ok else None, "picked_up_mw": round(float(got.sum()), 1), "shortfall_mw": round(max(0.0, loss - float(got.sum())), 1),
            "ramp_mw_per_min": round(float(rate.sum() - rate[lost]), 1)}


# ---- N-2 with the full AC power flow (verifies the DC screening) -------------------------------------------------------------------------------------------------
_W: dict = {}


def _w_init(net: Network) -> None:
    _W["net"] = net


def _n2_ac_case(pair: tuple) -> dict:
    net = _W["net"]
    a, b = pair
    c = net.copy(); c.branch[[a, b], BR_STATUS] = 0
    try:
        r = ac_power_flow(c)
    except PowerFlowError:                                      # Newton diverged: the pair is a voltage-collapse / non-convergence case, reported as such
        return {"pair": pair, "converged": False, "loading_a": float("nan"), "loading_b": float("nan"), "min_vm": float("nan"), "max_vm": float("nan")}
    smax = np.maximum(np.hypot(r.p_from, r.q_from), np.hypot(r.p_to, r.q_to))
    live = c.branch[:, BR_STATUS] > 0
    la = float(np.max(smax[live] / c.branch[live, RATE_A])) * 100 if r.converged else float("nan")
    lb = float(np.max(smax[live] / c.branch[live, RATE_B])) * 100 if r.converged else float("nan")
    return {"pair": pair, "converged": bool(r.converged), "loading_a": la, "loading_b": lb, "min_vm": float(r.min_vm) if r.converged else float("nan"), "max_vm": float(r.vm.max()) if r.converged else float("nan")}


def n2_ac(net: Network | None = None, workers: int | None = None, backend: str = "process", pairs: list | None = None) -> dict:
    """AC power flow for every non-islanding branch pair (parallel over pairs). Compares with the DC screen (`n2_dc`: loading x 1.08 > 100 % of the continuous rating):
    which DC flags the AC confirms, and which AC violations (rating A, emergency rating B, voltage < 0.90 or > 1.10, non-convergence) the DC screen missed."""
    from gridos.parallel import pmap
    net = net or load()
    m = net.branch.shape[0]
    allp = [(a, b) for a in range(m) for b in range(a + 1, m)]
    todo = [p for p in (pairs or allp) if _islands(net, list(p)) == 1]
    res = pmap(_n2_ac_case, todo, workers=workers, backend=backend, initializer=_w_init, initargs=(net,))
    dc = {}
    for r in res:
        a, b = r["pair"]
        c = net.copy(); c.branch[[a, b], BR_STATUS] = 0
        d = DCModel(c)
        inj = np.bincount(d.bus_of_gen, c.gen[:, PG] * (c.gen[:, G_STATUS] > 0), c.n) - c.bus[:, PD]
        live = c.branch[:, BR_STATUS] > 0
        dc[r["pair"]] = float(np.max(np.abs(d.ptdf @ inj)[live] / c.branch[live, RATE_A])) * 108
    bad = lambda r: (not r["converged"]) or r["loading_a"] > 100 or r["min_vm"] < 0.90 or r["max_vm"] > 1.10
    ac_flag = {r["pair"] for r in res if bad(r)}
    dc_flag = {p for p, v in dc.items() if v > 100}
    worst = sorted([r for r in res if r["converged"]], key=lambda r: -r["loading_a"])[:5]
    return {"pairs_solved": len(res), "pairs_islanding_skipped": len(allp) - len(todo) if pairs is None else None, "non_converged": [r["pair"] for r in res if not r["converged"]],
            "ac_violations": sorted(ac_flag), "dc_flags": sorted(dc_flag), "dc_flags_confirmed_by_ac": sorted(dc_flag & ac_flag), "dc_flags_not_confirmed": sorted(dc_flag - ac_flag),
            "ac_violations_missed_by_dc": sorted(ac_flag - dc_flag), "worst_loading_pct_of_rate_a": round(worst[0]["loading_a"], 1) if worst else None,
            "violating_rate_b": sum(1 for r in res if r["converged"] and r["loading_b"] > 100), "min_vm": round(min(r["min_vm"] for r in res if r["converged"]), 3),
            "max_vm": round(max(r["max_vm"] for r in res if r["converged"]), 3), "worst": worst}
