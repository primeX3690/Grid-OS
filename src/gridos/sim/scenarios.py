"""Simulation scenarios — each returns plain dict/arrays so they can feed tests, CLI, API and render."""
from __future__ import annotations
from gridos.nominal import nominal_frequency

import math
import random

import numpy as np

from gridos.common.types import GenKind, Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Battery, Generator, LoadBlock
from gridos.l1_twin.grid import GridTwin, Tie
from gridos.l2_mesh.mesh import MeshNetwork
from gridos.l3_packets.planner import balances, plan_packets
from gridos.l3_packets.router import EnergyRouter
from gridos.l4_ai.black_start import BlackStartOrchestrator
from gridos.l4_ai.dispatch import merit_order_dispatch
from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.l5_intel.carbon import CarbonLedger, mix_ef
from gridos.l5_intel.regions import REGIONS


AREA_REGION = {"IN": "IN", "NP": "NP", "EU": "EU", "UAE": "ME", "KSA": "KSA"}


def build_demo_area(name: str = "demo", f_nom: float = None, renewable_heavy: bool = True) -> Area:
    f_nom = nominal_frequency() if f_nom is None else f_nom
    a = Area(name, f_nom=f_nom)
    a.generators = [
        Generator("hydro-1", GenKind.HYDRO, 60, p_min=10, inertia_h=3.0, droop_r=0.05, tg=4, marginal_cost=3,
                  black_start_capable=True, startup_time_s=60, ramp_mw_s=3),
        Generator("gas-1", GenKind.GAS, 100, p_min=30, inertia_h=4.0, droop_r=0.05, tg=6, marginal_cost=55,
                  startup_time_s=240, ramp_mw_s=2),
        Generator("coal-1", GenKind.THERMAL, 150, p_min=60, inertia_h=5.0, droop_r=0.05, tg=8, marginal_cost=35,
                  startup_time_s=900, ramp_mw_s=1.5),
        Generator("solar-1", GenKind.SOLAR, 160, avail=0.85, marginal_cost=0, ramp_mw_s=1.0),
        Generator("wind-1", GenKind.WIND, 80, avail=0.55, marginal_cost=0, ramp_mw_s=0.7),
    ]
    a.batteries = [Battery("bess-1", e_cap_mwh=100, p_max=40, soc=0.7)]
    spec = [("hospital", 12, Priority.CRITICAL), ("water", 10, Priority.CRITICAL), ("telecom", 8, Priority.CRITICAL),
            ("municipal", 20, Priority.ESSENTIAL), ("industry", 30, Priority.ESSENTIAL)]
    spec += [(f"feeder-{i}", 20, Priority.NORMAL) for i in range(1, 7)]
    spec += [("ev-1", 20, Priority.DEFERRABLE), ("ev-2", 20, Priority.DEFERRABLE)]
    a.loads = [LoadBlock(n, p, pr) for n, p, pr in spec]      # 260 MW
    if not renewable_heavy:
        for g in a.generators:
            if not g.synchronous:
                g.avail = 0.2
    return a


def _settle(a: Area, agent: EdgeAgent | None, dt: float, seconds: float) -> None:
    merit_order_dispatch(a)
    for g in a.generators:
        g.p = g.p_set if g.synchronous else g.p_max * g.avail * g.curtail
    for _ in range(int(seconds / dt)):
        if agent:
            agent.step(dt)
        a.step(dt)


def synthetic_inertia(with_si: bool = True, duration_s: float = 60.0, dt: float = 0.05, trip: str = "gas-1") -> dict:
    """High-renewable island loses its largest synchronous unit; compare nadir/RoCoF."""
    a = build_demo_area(renewable_heavy=True)
    a.generators[2].online = False                      # coal not committed -> low inertia
    a.generators[2].p = 0.0
    a.generators[3].avail, a.generators[4].avail = 0.60, 0.55   # leaves ~100 MW for sync units
    agent = EdgeAgent(a, synthetic_inertia=with_si, secondary=True, ufls=True)
    _settle(a, agent, dt, 5.0)
    t, f, p_bat = [], [], []
    lost = a.trip_generator(trip)
    a.t = 0.0
    for _ in range(int(duration_s / dt)):
        agent.step(dt)
        a.step(dt)
        t.append(a.t); f.append(a.f); p_bat.append(a.batteries[0].p)
    f = np.array(f)
    return {"t": np.array(t), "f": f, "p_bat": np.array(p_bat), "lost_mw": lost, "dt": dt,
            "nadir_hz": float(f.min()), "max_rocof": float(np.max(np.abs(np.diff(f))) / dt),
            "ufls_events": list(agent.ufls_log), "renewable_share": a.renewable_share}


def black_start(max_time_s: float = 5400.0) -> dict:
    a = build_demo_area()
    rep = BlackStartOrchestrator(a, dt=0.1, max_time_s=max_time_s).run()
    return {"report": rep, "area": a}


def cyber_attack(n_nodes: int = 14, seconds: int = 120, seed: int = 11, jam: float = 0.25) -> dict:
    """Ring+chords mesh; two hostile nodes (liar + forger), jamming and an EMP-killed node."""
    rng = random.Random(seed)
    net = MeshNetwork(seed=seed, quorum=3)
    names = [f"n{i:02d}" for i in range(n_nodes)]
    for n in names:
        net.add_node(n)
    for i, n in enumerate(names):
        net.connect(n, names[(i + 1) % n_nodes], loss=0.03)
        net.connect(n, names[(i + 3) % n_nodes], loss=0.05)
    net.discover()
    liar, forger, killed = names[2], names[7], names[11]
    net.nodes[liar].hostile, net.nodes[forger].hostile = "liar", "forger"
    detect_t = {}
    net.set_jamming(names[4:6], jam)
    for t in range(seconds):
        if t == 30:
            net.kill(killed)
        for n in names:
            node = net.nodes[n]
            if not node.alive:
                continue
            true_f = 50.0 + 0.01 * math.sin(t / 7.0)
            val = true_f + rng.gauss(0, 0.004)
            if node.hostile == "liar" and t >= 10:
                val = 52.5                                  # false data injection
            net.publish(n, "telemetry", {"key": "f:grid", "value": round(val, 4)}, float(t))
        net.tick(float(t))
        net.tick(float(t) + 0.5)
        for bad in (liar, forger):
            if bad not in detect_t and net.quarantined_by_majority(bad):
                detect_t[bad] = t
    honest = [n for n in names if n not in (liar, forger)]
    wrongly = [h for h in honest if net.quarantined_by_majority(h)]
    ref = net.nodes[honest[0] if net.nodes[honest[0]].alive else honest[1]].ledger
    return {"net": net, "liar": liar, "forger": forger, "killed": killed, "detected_at_s": detect_t,
            "wrongly_quarantined": wrongly, "connectivity": net.connectivity(),
            "ledger_size": len(ref.txs), "ledger_acyclic": ref.acyclic(), "stats": net.stats}


def build_cross_border_twin() -> GridTwin:
    """5 areas incl. a real 50<->60 Hz boundary (UAE/GCC vs Saudi). Some corridors are hypothetical."""
    tw = GridTwin()

    def area(code, name, gens, load_mw):
        a = Area(name, f_nom=REGIONS[code].f_nom)
        a.generators = [Generator(f"{name}-{k.value}-{i}", k, mw, inertia_h=(4.0 if k.synchronous else 0.0), avail=av)
                        for i, (k, mw, av) in enumerate(gens)]
        a.loads = [LoadBlock(f"{name}-load", load_mw, Priority.NORMAL)]
        return tw.add_area(a)

    area("IN", "IN", [(GenKind.THERMAL, 9000, 1.0), (GenKind.SOLAR, 3000, 0.1), (GenKind.WIND, 1500, 0.3)], 11000)
    area("NP", "NP", [(GenKind.HYDRO, 2200, 1.0), (GenKind.SOLAR, 100, 0.1)], 1400)
    area("EU", "EU", [(GenKind.GAS, 6000, 1.0), (GenKind.WIND, 5000, 0.5), (GenKind.NUCLEAR, 4000, 1.0)], 12500)
    area("ME", "UAE", [(GenKind.GAS, 4000, 1.0), (GenKind.SOLAR, 7000, 0.9)], 4200)
    area("KSA", "KSA", [(GenKind.GAS, 4500, 1.0), (GenKind.SOLAR, 3000, 0.8)], 7000)
    tw.areas["KSA"].f_nom = 60.0
    tw.areas["KSA"].f = 60.0
    tw.add_tie(Tie("NP", "IN", 1000, "AC", 150))
    tw.add_tie(Tie("UAE", "KSA", 1800, "HVDC", 400))                      # 50<->60 Hz conversion
    tw.add_tie(Tie("UAE", "IN", 2500, "HVDC", 2000, hypothetical=True))
    tw.add_tie(Tie("UAE", "EU", 2500, "HVDC", 4500, hypothetical=True))
    return tw


def cross_border(duration_s: float = 900.0) -> dict:
    tw = build_cross_border_twin()
    router = EnergyRouter(tw)
    packets = plan_packets(tw, router, duration_s=duration_s)
    surplus, deficit, green = balances(tw)
    res = router.route(packets, surplus, green)
    router.apply(res)
    ledger = CarbonLedger()
    gw = MeshNetwork(seed=3, quorum=2)                      # one gateway node per area, ring topology
    names = list(tw.areas)
    for n in names:
        gw.add_node(n)
    for i, n in enumerate(names):
        gw.connect(n, names[(i + 1) % len(names)], loss=0.01)
    gw.discover()
    by_id = {p.packet_id: p for p in packets}
    for al in res.allocations:
        p = by_id[al.packet_id]
        src_kinds = {g.kind: g.p_max * g.avail for g in tw.areas[p.source].generators if g.online}
        ledger.publisher = lambda k, pl, src=p.source: gw.publish(src, k, pl, float(len(ledger.entries)))
        ledger.record(al.packet_id, p.source, p.dest, al.delivered_mw, duration_s,
                      mix_ef(src_kinds), REGIONS[AREA_REGION[p.dest]].grid_ef_g_per_kwh)
    for k in range(8):
        gw.tick(100.0 + k)
    gw.anti_entropy()
    carbon_on_ledger = min(sum(1 for t in n.ledger.txs.values() if t.kind == "carbon") for n in gw.nodes.values())
    return {"twin": tw, "packets": packets, "result": res, "surplus": surplus, "deficit": deficit, "carbon": ledger,
            "gateway_mesh": gw, "carbon_txs_on_every_ledger": carbon_on_ledger}


def network_down(duration_s: float = 120.0, dt: float = 0.05) -> dict:
    """Total outage of Internet + mesh + GPS: a generator trips while NO remote link exists.
    The edge agent must stabilise the island from local measurements alone, then resume remote
    dispatch when comms return."""
    a = build_demo_area()
    a.generators[2].online = False; a.generators[2].p = 0.0
    a.generators[3].avail, a.generators[4].avail = 0.60, 0.55
    agent = EdgeAgent(a, dispatch_timeout_s=20.0)
    _settle(a, agent, dt, 3.0)
    a.t = 0.0
    agent.receive_dispatch({"hydro-1": a.generators[0].p_set})
    net = MeshNetwork(seed=5)
    for i in range(6):
        net.add_node(f"e{i}")
    for i in range(6):
        net.connect(f"e{i}", f"e{(i + 1) % 6}")
    net.discover()
    f, t_trace, tripped, restored = [], [], False, False
    f_at_resume = None
    for _ in range(int(duration_s / dt)):
        if a.t >= 5.0 and agent.comms_up and not restored:
            agent.comms_up = False                     # Internet/GPS gone
            for n in net.nodes:
                net.kill(n)                            # mesh fully dead (EMP / jamming)
        if a.t >= 10.0 and not tripped:
            a.trip_generator("gas-1"); tripped = True
        if a.t >= 80.0 and not restored:
            agent.comms_up = True; restored = True
            f_at_resume = a.f
            agent.receive_dispatch({"hydro-1": a.generators[0].p_set})
        agent.step(dt); a.step(dt)
        f.append(a.f); t_trace.append(a.t)
    f = np.array(f); t_arr = np.array(t_trace)
    window = (t_arr > 50) & (t_arr < 80)
    return {"t": t_arr, "f": f, "nadir_hz": float(f.min()), "f_final_hz": float(f[-1]),
            "f_mean_before_resume": float(f[window].mean()), "max_dev_before_resume": float(np.abs(f[window] - 50).max()),
            "autonomous_events": list(agent.events), "ufls_events": list(agent.ufls_log),
            "mesh_connectivity_during_outage": net.connectivity(), "blackout_avoided": bool(f.min() > 47.5 and a.energized)}


def mesh_partition_recovery(n_nodes: int = 12, split_s: int = 20, seed: int = 21) -> dict:
    """Mesh is cut in two; each half keeps operating on its own ledger; after healing the replicas converge."""
    net = MeshNetwork(seed=seed, quorum=3)
    names = [f"m{i:02d}" for i in range(n_nodes)]
    for n in names:
        net.add_node(n)
    for i, n in enumerate(names):
        net.connect(n, names[(i + 1) % n_nodes], loss=0.02)
        net.connect(n, names[(i + 2) % n_nodes], loss=0.02)
    net.discover()
    a, b = names[: n_nodes // 2], names[n_nodes // 2:]
    for t in range(5):                                       # healthy phase
        for n in names:
            net.publish(n, "telemetry", {"key": "f:grid", "value": 50.0}, float(t))
        net.tick(float(t))
    cut = net.partition(a, b)
    for t in range(5, 5 + split_s):                          # split phase
        for n in names:
            net.publish(n, "telemetry", {"key": "f:grid", "value": 50.0}, float(t))
        net.tick(float(t))
    diverged = not net.converged()
    healed = net.heal()
    moved = net.anti_entropy()
    ref = net.nodes[names[0]].ledger
    return {"links_cut": cut, "links_healed": healed, "diverged_during_split": diverged,
            "txs_reconciled": moved, "converged_after_heal": net.converged(),
            "ledger_size": len(ref.txs), "acyclic": ref.acyclic()}


def _coupled_build(margin: float, agc: bool = True, trip_pct: float = 130.0, case: str = "ieee30"):
    from gridos.l1_twin.coupling import CoupledGrid, CoupledSimulation, areas_from_network
    from gridos.l1_twin.multiarea import MultiAreaSystem
    from gridos.l1_twin.powerflow import Network, partition_zones
    from gridos.l4_ai.agc import AGC
    net = Network.from_json(case).with_derived_ratings(margin)
    zones = partition_zones(net, 2)
    areas = areas_from_network(net, zones)
    grid = CoupledGrid(net, areas, zones, trip_pct=trip_pct)
    ms = MultiAreaSystem(areas)
    sim = CoupledSimulation(ms, grid)
    sim.add_zone_tie(0, 1)
    if agc:
        ms.agc = AGC().bind(ms)
    agents = [EdgeAgent(a, secondary=False, synthetic_inertia=False) for a in areas.values()]
    return sim, areas, agents


def coupled_contingency(margin: float = 1.5, load_step_frac: float = 0.5, agc: bool = True,
                        duration_s: float = 90.0, case: str = "ieee30") -> dict:
    """IEEE network + frequency twin co-simulated. A demand surge hits zone Z1; frequency, tie flow, bus
    voltages, line loading and protection (trips -> islanding -> blackout) respond together."""
    sim, areas, agents = _coupled_build(margin, agc, case=case)

    def surge(s):
        a = s.msys.areas["Z1"]
        a.loads.append(LoadBlock("surge", load_step_frac * a.demand_mw, Priority.NORMAL))

    r = sim.run(duration_s, events=[(5.0, surge)], agents=agents)
    r["energized"] = {n: a.energized for n, a in areas.items()}
    r["margin"], r["load_step_frac"], r["agc"] = margin, load_step_frac, agc
    return r


def multi_area(agc: bool = True, duration_s: float = 90.0, load_step_frac: float = 0.5) -> dict:
    """Same demand surge in zone Z1: (a) AC-interconnected with tie swing + AGC, (b) the interchange frozen
    at its pre-event schedule (HVDC-like fixed transfer: no inertia or governor sharing across the border)."""
    out = {}
    for mode in ("interconnected", "fixed_schedule"):
        sim, areas, agents = _coupled_build(1.5, agc and mode == "interconnected")
        if mode == "fixed_schedule":
            flow = sim.ties[0][0].flow_mw
            names = list(areas)
            sim.msys.scheduled_import_mw = {names[0]: -flow, names[1]: flow}
            sim.msys.ties.clear(); sim.ties.clear()
        def surge(s):
            a = s.msys.areas["Z1"]
            a.loads.append(LoadBlock("surge", load_step_frac * a.demand_mw, Priority.NORMAL))
        out[mode] = sim.run(duration_s, events=[(5.0, surge)], agents=agents)
    return out


def voltage_demo(controls: bool = True, load_ramp: float = 1.45, duration_s: float = 240.0, case: str = "ieee30",
                 oel: dict | None = None) -> dict:
    """Heavy-load ramp on an IEEE network inside the coupled model. With controls: AVR (generators hold V until their
    reactive limit — reported as AVR_LIMIT), on-load tap changers (30 s then 5 s delays, deadband) and switched shunts."""
    from gridos.l1_twin.coupling import CoupledGrid, CoupledSimulation, areas_from_network
    from gridos.l1_twin.multiarea import MultiAreaSystem
    from gridos.l1_twin.powerflow import Network, ac_power_flow, partition_zones
    from gridos.l4_ai.agc import AGC
    from gridos.l4_ai.voltage import ShuntBank, VoltageController, auto_oltc
    net = Network.from_json(case).with_derived_ratings(2.5)
    base = ac_power_flow(net)
    zones = partition_zones(net, 2)
    areas = areas_from_network(net, zones)
    weak = [int(net.bus[i, 0]) for i in np.argsort(base.vm)[:3]]
    vc = None
    if controls:
        vc = VoltageController(oltcs=auto_oltc(net, base.vm, first_delay_s=20.0, next_delay_s=5.0),
                               shunts=[ShuntBank(b, mvar_per_step=8.0, max_steps=4, v_on=0.955, v_off=1.06, delay_s=10.0) for b in weak])
    grid = CoupledGrid(net, areas, zones, trip_pct=400.0, enforce_q_lims=True, voltage=vc, oel=oel)
    ms = MultiAreaSystem(areas)
    sim = CoupledSimulation(ms, grid, couple_every_s=1.0)
    sim.add_zone_tie(0, 1)
    ms.agc = AGC().bind(ms)
    agents = [EdgeAgent(a, secondary=False, synthetic_inertia=False) for a in areas.values()]
    base_p = {n: {l.name: l.p_mw for l in a.loads} for n, a in areas.items()}

    def ramp(t, s):
        k = 1.0 + (load_ramp - 1.0) * min(max((t - 5.0) / 40.0, 0.0), 1.0)
        for n, a in s.msys.areas.items():
            for l in a.loads:
                l.p_mw = base_p[n][l.name] * k
    sim.pre_hooks.append(ramp)
    sim.advance(duration_s, 0.05, agents)
    r = sim.results()
    r["vc"] = vc
    r["min_vm_series"] = r["min_vm"]
    r["weak_buses"] = weak
    return r


def hvdc_support(mode: str = "FREQ_SUPPORT", emergency: bool = False, f_nom_b: float = 50.0, surge_mw: float = 60.0,
                 duration_s: float = 60.0, dt: float = 0.05, dynamic: bool = False, dc_fault: tuple | None = None) -> dict:
    """Two asynchronous areas joined only by an HVDC link. A demand surge in B: constant-power order vs
    frequency-difference support vs emergency power control (works for 50<->60 Hz because it acts on per-unit deviation)."""
    from gridos.l1_twin.hvdc import HVDCController, HVDCLink
    from gridos.l1_twin.multiarea import MultiAreaSystem
    A, B = build_demo_area("A"), build_demo_area("B", f_nom=f_nom_b)
    order = 40.0
    link = HVDCLink("DC-AB", "A", "B", rating_mw=120.0, p_order_mw=order, mode=mode, droop_mw_per_pu=6000.0,
                    emergency=emergency, emergency_hz=0.3, p_actual=order)
    if dynamic:                                            # DC-line transients: AC powers come from the DC-side model
        from gridos.l1_twin.hvdc_dynamic import DCLineModel
        link.dynamic = DCLineModel(rating_mw=link.rating_mw)
        for _ in range(100):                               # settle the DC side at the power order before t=0
            link.p_ac_from_mw, link.p_ac_to_mw = link.dynamic.step(0.01, order)
        link.dynamic.p_cmd = order / link.rating_mw
        link.dynamic.log.clear()
    _, imp_b = link.injections(order if not dynamic else None)
    for a, dem in ((A, A.nominal_load_mw + order), (B, B.nominal_load_mw - imp_b)):
        merit_order_dispatch(a, dem)
        for g in a.generators:
            g.p = g.p_set if g.synchronous else g.p_max * g.avail * g.curtail
    ms = MultiAreaSystem({"A": A, "B": B})
    ms.hvdc = HVDCController([link])
    agents = [EdgeAgent(A, secondary=False, synthetic_inertia=False), EdgeAgent(B, secondary=False, synthetic_inertia=False)]
    t, fa, fb, pl = [], [], [], []
    for i in range(int(duration_s / dt)):
        if i == int(5.0 / dt):
            B.loads.append(LoadBlock("surge", surge_mw, Priority.NORMAL))
        if dynamic and dc_fault:
            if i == int(dc_fault[0] / dt):
                link.dynamic.inject_fault(True)
            if i == int(dc_fault[1] / dt):
                link.dynamic.inject_fault(False)
        for ag in agents:
            ag.step(dt)
        ms.step(dt)
        t.append(ms.t); fa.append(A.f); fb.append(B.f); pl.append(link.p_ac_to_mw if dynamic else link.p_actual)
    fa, fb = np.array(fa), np.array(fb)
    return {"t": np.array(t), "fA": fa, "fB": fb, "p": np.array(pl), "nadir_B_pu": float(((fb - f_nom_b) / f_nom_b).min()),
            "nadir_A_pu": float(((fa - 50.0) / 50.0).min()), "nadir_B_hz": float(fb.min()), "log": list(link.log),
            "p_max_mw": float(np.max(np.abs(pl))), "p_during_fault_mw": (float(pl[int(dc_fault[0] / dt) + 1]) if (dynamic and dc_fault) else None)}


def generator_protection_demo(ufls: bool = True, lose: tuple = ("coal-1",), duration_s: float = 120.0, dt: float = 0.05) -> dict:
    """Severe generation loss in a renewable-heavy island. Generators have under/over-frequency/voltage protection.
    With the UFLS ladder acting first the island survives; without it, remaining machines trip one after another."""
    from gridos.l4_ai.gen_protection import GeneratorProtection
    a = build_demo_area()
    a.generators[3].avail, a.generators[4].avail = 0.35, 0.35          # dull day: modest renewable output
    agent = EdgeAgent(a, synthetic_inertia=False, secondary=True, ufls=ufls)
    _settle(a, agent, dt, 3.0)
    prot = GeneratorProtection()
    t, f = [], []
    a.t = 0.0
    for i in range(int(duration_s / dt)):
        if i == int(5.0 / dt):
            for n in lose:
                a.trip_generator(n)
        agent.step(dt)
        a.step(dt)
        prot.step(a.t, dt, {"island": a})
        t.append(a.t); f.append(a.f)
    f = np.array(f)
    return {"t": np.array(t), "f": f, "nadir_hz": float(f[f > 0].min()) if (f > 0).any() else 0.0, "gen_trips": list(prot.trips),
            "blackout": not a.energized, "ufls_events": list(agent.ufls_log), "shed_mw": float(sum(x[2] for x in agent.ufls_log))}


def hvdc_dc_transients() -> dict:
    """DC-line transient cases on a 120 MW VSC link: power-order step, AC-voltage dip at the voltage-controlling end,
    DC pole-to-pole fault with blocking and restart, and flow reversal. Returns per-case traces (ms resolution)."""
    from gridos.l1_twin.hvdc_dynamic import DCLineModel
    cases = {}

    def run(name, T, order, vac_b=None, fault=None, dt=0.002):
        m = DCLineModel(); rows = []; t = 0.0
        while t < T - 1e-12:
            if fault and abs(t - fault[0]) < dt / 2: m.inject_fault(True)
            if fault and abs(t - fault[1]) < dt / 2: m.inject_fault(False)
            pa, pb = m.step(dt, order(t), vac_b=(vac_b(t) if vac_b else 1.0)); t += dt
            rows.append((t, pa, pb, m.va, m.vb))
        a = np.array(rows)
        cases[name] = {"t": a[:, 0], "p_a": a[:, 1], "p_b": a[:, 2], "v_a": a[:, 3], "v_b": a[:, 4], "log": list(m.log)}
    run("power_step", 2.0, lambda t: 0.0 if t < 0.3 else 100.0)
    run("ac_dip", 3.0, lambda t: 100.0, vac_b=lambda t: 0.5 if 1.0 <= t < 1.2 else 1.0)
    run("dc_fault", 3.0, lambda t: 100.0, fault=(1.0, 1.05), dt=0.001)
    run("reversal", 3.0, lambda t: 100.0 if t < 1.0 else -100.0)
    return cases
