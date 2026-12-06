"""Frozen cascade demo on the user-supplied grid: Line A fails -> Line B overloads -> GRID-OS stops it at step 3.

Inputs come straight from the user's spec JSON and timeline CSV (area loads replayed up to the spike). The spec has no
generation/wiring, so grid_assumptions.json supplies them. With nameplate limits no line can overload at these loads, so
the demo applies `stress_derate` to every thermal limit (documented; set derate=1.0 for nameplate -> no cascade).
"""
from __future__ import annotations

import numpy as np

from gridos.cosim.link import ReliableChannel, SimLink
from gridos.l1_twin.coupling import CoupledGrid, CoupledSimulation, areas_from_network
from gridos.l1_twin.gridspec import build_user_network, load_assumptions, load_grid_spec, load_timeline
from gridos.l1_twin.hvdc import HVDCController, HVDCLink
from gridos.l1_twin.multiarea import MultiAreaSystem
from gridos.l1_twin.powerflow import BR_STATUS
from gridos.l4_ai.agc import AGC
from gridos.l4_ai.cascade_guard import CascadeGuard, classify_timeline
from gridos.l4_ai.edge_agent import EdgeAgent


class LoadReplay:
    """Replays the user's CSV area loads as demand (scales every block of an area); holds the last value after t_end."""

    def __init__(self, timeline: list[dict], names: list[str], t_end: float):
        self.tl, self.names, self.t_end = timeline, names, t_end
        self.base = None

    def __call__(self, t, sim):
        areas = [sim.msys.areas[n] for n in self.names]
        if self.base is None:
            self.base = [{l.name: l.p_mw for l in a.loads} for a in areas]
            self.l0 = [sum(b.values()) for b in self.base]
        tt = min(t, self.t_end)
        ts = [r["t"] for r in self.tl]
        for k, a in enumerate(areas):
            target = np.interp(tt, ts, [r["loads"][k] for r in self.tl])
            f = target / self.l0[k]
            for l in a.loads:
                l.p_mw = self.base[k][l.name] * f


def central_delay_fn(up: ReliableChannel, down: ReliableChannel, step_s: float = 0.5, compute_s: float = 0.01):
    """Centralised variant: telemetry waits for the next 0.5 s exchange boundary, then rides the uplink, then the downlink."""
    counter = {"k": 0}

    def fn(t_detect: float):
        k = counter["k"]; counter["k"] += 1  # consecutive step ids keep the in-order receivers gap-free
        t_x = (int(t_detect / step_s) + 1) * step_s
        r_up = up.send(k, b"telemetry", t_x, horizon_s=3.0)
        if not r_up.delivered:
            return None
        r_dn = down.send(k, b"command", r_up.t_delivered + compute_s, horizon_s=3.0)
        return r_dn.t_delivered if r_dn.delivered else None
    return fn


def build(derate: float | None = None, guard: str = "edge", hvdc: bool = False, comms: dict | None = None,
          couple_every_s: float = 0.1, target_pct: float = 100.0, enforce_q_lims: bool = False, voltage=None,
          generation_mw: dict | None = None):
    spec, ass, tl = load_grid_spec(), load_assumptions(), load_timeline()
    if generation_mw:
        ass["generation_mw"] = {**ass["generation_mw"], **{str(k): v for k, v in generation_mw.items()}}
    loads0 = {aid: tl[0]["loads"][i] for i, aid in enumerate([1, 2, 3])}
    ug = build_user_network(spec, ass, loads0, derate)
    areas = areas_from_network(ug.net, ug.zones, ug.names, ug.priority_by_bus)
    links = []
    if hvdc:
        links = [HVDCLink("DC-7-2", ug.names[1], ug.names[0], from_bus=7, to_bus=2, rating_mw=120.0, emergency=False)]
    grid = CoupledGrid(ug.net, areas, ug.zones, trip_pct=spec.trip_pu * 100.0, trip_delay_s=spec.trip_delay_s,
                       enforce_q_lims=enforce_q_lims, voltage=voltage, hvdc=links)
    msys = MultiAreaSystem(areas)
    if links:
        msys.hvdc = HVDCController(links)
    sim = CoupledSimulation(msys, grid, couple_every_s=couple_every_s)
    sim.add_zone_tie(0, 1); sim.add_zone_tie(1, 2)
    msys.agc = AGC().bind(msys)
    agents = [EdgeAgent(a, secondary=False, synthetic_inertia=False) for a in areas.values()]
    sim.pre_hooks.append(LoadReplay(tl, ug.names, t_end=2.0))
    g = None
    if guard in ("edge", "central"):
        fn = None
        if guard == "central":
            c = comms or {}
            if c.get("engine") == "ns3":               # real ns-3 network model instead of the built-in link model
                from gridos.cosim.ns3_link import Ns3Link, reset_world
                reset_world()
                kw = {k: v for k, v in c.items() if k != "engine"}
                up = ReliableChannel(Ns3Link(run=1, **kw), Ns3Link(run=2, **kw), channel=0)
                down = ReliableChannel(Ns3Link(run=3, **kw), Ns3Link(run=4, **kw), channel=1)
            else:
                up = ReliableChannel(SimLink(**c.get("up", {})), SimLink(seed=9), channel=0)
                down = ReliableChannel(SimLink(**c.get("down", {"seed": 5})), SimLink(seed=10), channel=1)
            fn = central_delay_fn(up, down, spec.exchange_step_s)
        g = CascadeGuard(ug.line_rows, trip_pct=spec.trip_pu * 100.0, trip_delay_s=spec.trip_delay_s,
                         target_pct=target_pct, use_hvdc=hvdc, delay_fn=fn)
        sim.guards.append(g)
    return sim, ug, g, agents, tl


def run_cascade(guard: str = "edge", derate: float | None = None, hvdc: bool = False, comms: dict | None = None,
                duration_s: float = 8.0, t_fail: float = 1.8, line_a: str = "L1-6", restore_line_at: float | None = None,
                generation_mw: dict | None = None) -> dict:
    sim, ug, g, agents, tl = build(derate, guard, hvdc, comms, generation_mw=generation_mw)
    row_a = ug.line_rows[line_a]
    sim.schedule(t_fail, lambda s: s.grid.live.branch.__setitem__((row_a, BR_STATUS), 0))
    if restore_line_at is not None:
        sim.schedule(restore_line_at, lambda s: s.grid.live.branch.__setitem__((row_a, BR_STATUS), 1))
    sim.advance(duration_s, 0.02, agents)
    r = sim.results()
    ids = list(ug.line_rows)
    r["line_ids"] = ids
    r["line_loading"] = {lid: r["loading"][:, row] for lid, row in ug.line_rows.items()}
    r["trips"] = [e for e in r["events"] if e[1] == "TRIP"]
    r["steps"] = [] if g is None else [vars(s) for s in g.steps]
    r["guard"] = g
    r["areas"] = {n: a.energized for n, a in sim.msys.areas.items()}
    r["names"] = ug.names
    r["timeline_rows"] = timeline_from_results(r, ug.names)
    r["statuses"] = classify_timeline(r["timeline_rows"])
    r["sim"] = sim
    return r


def timeline_from_results(r: dict, names: list[str], sample_s: float = 0.5) -> list[dict]:
    t = r["t"]
    g = r.get("guard")
    t_act = g.t_act if (g is not None and g.shed) else None
    rows, loading = [], r["line_loading"]
    trip_pct = 125.0
    for ts in np.arange(0.0, t[-1] + 1e-9, sample_s):
        i = int(np.argmin(np.abs(t - max(ts, t[0]))))
        over = any(np.isfinite(v[i]) and v[i] > trip_pct for v in loading.values())
        rows.append({"t": round(float(ts), 2), "loads": [float(r[f"nominal:{n}"][i]) for n in names],
                     "f": float(r[f"f:{names[1]}"][i]), "overload": bool(over),
                     "shed": bool(t_act is not None and ts - sample_s < t_act <= ts + 1e-9)})
    return rows


def compare_with_csv(r: dict) -> dict:
    """Same status labels, same order, as the user's reference timeline?"""
    ref = [row["status"] for row in load_timeline()]
    def dedup(seq):
        out = []
        for s in seq:
            if not out or out[-1] != s:
                out.append(s)
        return out
    mine = dedup(r["statuses"])
    return {"reference": dedup(ref), "mine": mine, "same_sequence": mine == dedup(ref)}


def cascade_sensitivity(derates=(1.0, 0.6, 0.4, 0.35, 0.3, 0.2), gen_area1=(90.0, 60.0, 40.0)) -> list[dict]:
    """How much do the two assumptions (thermal derating, local generation in the north zone) matter?
    `critical_derate` is exact: post-contingency flow on Line B at the CSV spike loads divided by (threshold x nameplate).
    Do not sweep north-zone generation to 0: a zone with no voltage/frequency source collapses at t=0 in the frequency model."""
    from gridos.l1_twin.powerflow import ac_power_flow
    spec, ass, tl = load_grid_spec(), load_assumptions(), load_timeline()
    spike = {i + 1: v for i, v in enumerate(tl[4]["loads"])}
    nameplate_b = next(l["thermal_limit_mva"] for l in spec.lines if l["line_id"] == "L2-7")
    rows = []
    for g in gen_area1:
        a2 = {**ass, "generation_mw": {**ass["generation_mw"], "1": g}}
        ug = build_user_network(spec, a2, spike, derate=1.0)
        r = ac_power_flow(ug.net.with_branch_out(ug.line_rows["L1-6"]))
        k = ug.line_rows["L2-7"]
        s_post = float(max(np.hypot(r.p_from[k], r.q_from[k]), np.hypot(r.p_to[k], r.q_to[k])))
        row = {"area1_generation_mw": g, "post_contingency_lineB_mva": round(s_post, 1),
               "critical_derate": round(s_post / (spec.trip_pu * nameplate_b), 3), "cases": []}
        for d in derates:
            none = run_cascade("none", derate=d, generation_mw={1: g}, duration_s=5.0)
            edge = run_cascade("edge", derate=d, generation_mw={1: g}, duration_s=5.0)
            row["cases"].append({"derate": d, "cascade_without_automation": bool(none["trips"]),
                                 "trips_with_grid_os": len(edge["trips"]), "shed_mw": round(float(edge["guard"].shed_mw), 1)})
        rows.append(row)
    return rows
