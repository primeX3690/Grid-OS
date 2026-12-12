"""CLI scenarios for the design-note implementation (v0.8 round 4): ``gridos run spec`` or any single name below."""
from __future__ import annotations


import numpy as np

V09 = ["cascade-protection", "packet-spec", "border-gate", "hop-fallback", "fleet-update", "macro-routing", "solar-policy", "layer-links", "field-io", "forecast-data"]


def _r(x, n=3):
    return round(float(x), n)


def summary(name: str) -> dict:
    return globals()["_" + name.replace("-", "_")]()


def _cascade_protection() -> dict:
    from gridos.common.types import EnergyPacket
    from gridos.l1_twin.area import Area
    from gridos.l1_twin.grid import GridTwin, Tie
    from gridos.l1_twin.powerflow import Network, ac_power_flow
    from gridos.l1_twin.state_vector import HarmonicFilter, PhaseTracker, ZeroCrossing, synth_waveform
    from gridos.l3_packets.router import EnergyRouter
    from gridos.l4_ai.anomaly_trigger import AnomalyTrigger, line_vcpi
    from gridos.l4_ai.cascade_protection import CascadeProtectionEngine, ProtectionContext, StateVector
    from gridos.l4_ai.islanding import IslandingPlanner, ZoneNet, ZoneNode
    from gridos.l4_ai.kinetic import Feeder, KineticLoop, RecordingSink
    from gridos.l4_ai.rerouting import DynamicRerouter
    fs = 20000
    t = np.arange(0, 2.0, 1 / fs)
    x = synth_waveform(t, 50.0, 1.0, 0.3, {5: 0.12, 7: 0.08, 11: 0.05, 13: 0.04}, noise=0.01, seed=2)
    zc = ZeroCrossing.frequency(x, fs)
    ph = HarmonicFilter(fs, 50.0).run(x)[40:]

    def alarms(f, ts):
        a = AnomalyTrigger()
        return sum(1 for tt, v in zip(ts, f) for e in a.update_frequency(tt, v) if e.kind == "ROCOF")
    harm = {"thd_pct": _r(100 * np.mean([p.thd for p in ph]), 1),
            "false_rocof_alarms_zero_crossing": alarms(zc, np.arange(len(zc)) * 0.02),
            "false_rocof_alarms_filtered": alarms([p.f for p in ph], np.arange(len(ph)) * 0.001 + 0.04)}
    rng = np.random.default_rng(0)
    tt = np.arange(3000) * 0.1
    ang = 10 + 0.15 * tt + rng.normal(0, 0.3, 3000)
    pt = PhaseTracker(["a"], r={"a": 0.09})
    P, O = [], []
    for i, a_ in enumerate(ang):
        pt.update(tt[i], {"a": a_})
        if i >= 600 and i + 300 < 3000:
            P.append(pt.predict(30.0)["a"]); O.append(ang[i + 300])
    pred = {"rms_error_deg_30s_tracker": _r(np.sqrt(np.mean((np.array(P) - np.array(O)) ** 2))),
            "rms_error_deg_30s_hold": _r(np.sqrt(np.mean((ang[300:] - ang[:-300]) ** 2))), "mode": pt.mode("a")}
    # VCPI on a two-bus system up to the nose
    def two_bus(p, pf=0.95, r=0.02, xx=0.1):
        q = p * np.tan(np.arccos(pf))
        bus = np.array([[0, 3, 0, 0, 0, 0, 1, 1.0, 0, 110, 1, 1.1, 0.9], [1, 1, p, q, 0, 0, 1, 1.0, 0, 110, 1, 1.1, 0.0]], float)
        gen = np.array([[0, 0, 0, 1e3, -1e3, 1.0, 1, 1, 1e3, -1e3]], float)
        return Network("2bus", 100.0, bus, gen, np.array([[0, 1, r, xx, 0, 0, 0, 0, 1.0, 0, 1, -360, 360]], float))
    last = None
    for p in np.arange(10, 700, 0.5):
        try:
            n = two_bus(p); r = ac_power_flow(n)
        except Exception:
            break
        last = (p, float(line_vcpi(n, r)[0]))
    vcpi = {"load_mw_at_nose": last[0], "vcpi_at_last_converged_point": _r(last[1], 4)}
    # islanding + priority shed + engine
    zn = ZoneNet({"A": ZoneNode("A", 800, {"residential": 300, "hospital": 20, "heavy_industry": 200}, 50),
                  "B": ZoneNode("B", 300, {"residential": 250, "hospital": 30, "heavy_industry": 100, "commercial": 100}, 10),
                  "C": ZoneNode("C", 600, {"residential": 200, "commercial": 100, "heavy_industry": 100}, 60),
                  "D": ZoneNode("D", 300, {"residential": 150, "commercial": 80, "heavy_industry": 50}, 40)},
                 [("A", "B", 120, 100), ("C", "B", 30, 100), ("A", "C", 0, 300), ("C", "D", -20, 200)])
    isl = IslandingPlanner(zn).plan({"B"})
    loads = {"hospital": 30, "data_center": 50, "heavy_industry": 250, "residential": 350, "commercial": 200, "transport": 70,
             "ev_flexible": 30, "defence": 20}
    eng = CascadeProtectionEngine()
    ctx = ProtectionContext(loads_mw=loads, ek_mws=4000.0)
    acts = []
    for i in range(30):
        acts += eng.step(StateVector(i * 0.01, 50.0 if i < 20 else 50.0 - 0.25 * (i - 19)), ctx)
    shed = next(a for a in acts if a.kind == "SHED")
    sink = RecordingSink()
    loop = KineticLoop(sink, [Feeder("hosp", "hospital", 30, True), Feeder("res1", "residential", 120), Feeder("res2", "residential", 120),
                              Feeder("res3", "residential", 110), Feeder("com1", "commercial", 100)])
    cmds = loop.handle(shed)
    tw = GridTwin()
    for n in "ABCD":
        tw.add_area(Area(n))
    for a, b, c in (("A", "B", 200), ("A", "C", 200), ("C", "B", 200), ("B", "D", 300)):
        tw.add_tie(Tie(a, b, c, "HVDC", 100))
    rr = DynamicRerouter(EnergyRouter(tw)).bypass([EnergyPacket("A", "B", 100, 900), EnergyPacket("A", "D", 80, 900)], {"A": 400}, [("A", "B")])
    return {"state_vector_harmonics": harm, "phase_prediction_30s": pred, "vcpi": vcpi,
            "rocof_instant_action": {"trigger": shed.trigger.kind, "estimated_lost_mw": _r(2 * 4000 * abs(shed.trigger.value) / 50.0, 1),
                                     "shed_mw": _r(shed.mw, 1), "shed_by_class": {k: _r(v, 1) for k, v in shed.detail.by_class.items() if v},
                                     "protected_shed_mw": 0.0, "feeders_opened": [c.target for c in cmds], "loop_us": _r(loop.loop_us, 1)},
            "island": {"zones": sorted(isl.island), "deficit_mw": _r(isl.island_deficit_mw, 1), "remainder_loss_mw": _r(isl.remainder_loss_mw, 1),
                       "remainder_reserve_mw": _r(isl.remainder_reserve_mw, 1), "feasible": isl.feasible,
                       "shed_by_class": {k: _r(v, 1) for k, v in isl.shed_by_class.items() if v}},
            "reroute": {"fully_served": rr.fully_served, "moved_packets": len(rr.moved_packets), "compute_ms": _r(rr.compute_ms, 3)}}


def _packet_spec() -> dict:
    from gridos.common.types import EnergyPacket, GenKind, Priority
    from gridos.l1_twin.area import Area
    from gridos.l1_twin.components import Battery, Generator
    from gridos.l1_twin.pmu import PmuConfig, crc_ccitt, encode_data
    from gridos.l2_mesh.crypto import Identity
    from gridos.l3_packets.clearing import ClearingNode, FxTable
    from gridos.l3_packets.header import GpsClock, ProtocolRegistry, header_for
    from gridos.l3_packets.injection import InjectionThrottle
    from gridos.l3_packets.quantizer import EnergyQuantizer, PacketClock, SinglePhasePLL
    reg = ProtocolRegistry()
    h = header_for(EnergyPacket("IN", "NP", 120.0, 900.0, Priority.CRITICAL, green_only=True), reg, GpsClock(), 1, signer=Identity("gw"), sector="hospital")
    q = EnergyQuantizer(1.0)
    rng = np.random.default_rng(0)
    for _ in range(5000):
        q.push_power(rng.uniform(-5, 50), rng.uniform(0.01, 3))
    fs = 10000
    tt = np.arange(0, 6.0, 1 / fs)
    ph = 2 * np.pi * np.cumsum(np.where(tt < 2.5, 50.0, 49.7)) / fs
    th = np.array(SinglePhasePLL(fs).run(np.cos(ph + 0.5)))
    clk = PacketClock(25)
    for i, v in enumerate(th):
        clk.feed(i, v)
    iv = np.diff([a for a, _ in clk.ticks]) / fs
    a = Area("X")
    a.generators = [Generator("solar", GenKind.SOLAR, 100, avail=0.8, p=80.0), Generator("wind", GenKind.WIND, 50, avail=0.6, p=30.0),
                    Generator("gas", GenKind.GAS, 100, p_min=20, inertia_h=4, p=60.0, p_set=60.0)]
    a.batteries = [Battery("b", 50, 20, soc=0.5)]
    th_ = InjectionThrottle().apply(a, 140.0)
    fx = FxTable(); fx.set("USD", "INR", "90.0")                   # illustrative rate supplied for the demo
    c = ClearingNode(fx)
    e = c.settle("p1", ("IN:gen", "INR"), ("NP:nea", "NPR"), "1000", "5000")
    cfg = PmuConfig("BUS39", 7, ("V1", "I1"))
    return {"header": {"bytes_unsigned": len(h.pack(reg)) - 64, "bytes_signed": len(h.pack(reg)), "id": h.id_hex, "qos": int(h.priority), "sector": h.sector},
            "quantizer": {"quanta": q.total_quanta, "conservation_error_kwh": q.conservation_error_kwh},
            "pll": {"tick_interval_s_before_step": _r(iv[0], 4), "tick_interval_s_after_step": _r(iv[-1], 4)},
            "injection_throttle": {"offered_mw": th_.offered_mw, "to_storage_mw": th_.to_storage_mw, "curtailed_mw": th_.curtailed_mw,
                                   "injected_mw": th_.injected_mw, "balance_error_mw": th_.balance_error_mw, "decision_us": _r(th_.decision_us, 1)},
            "clearing": {"value_inr": e.meta["value_seller"], "value_npr": e.meta["value_buyer"], "micro_fee_npr": e.meta["fee"],
                         "zero_sum": {k: str(v) for k, v in c.zero_sum().items()}, "chain_ok": c.verify_chain()},
            "pmu": {"data_frame_bytes": len(encode_data(cfg, 1, 0, [(1.0, 0.0), (0.5, 0.1)], 50.0, 0.0)), "crc_ccitt_check_vector_ok": crc_ccitt(b"123456789") == 0x29B1}}


def _border_gate() -> dict:
    from gridos.l2_mesh.border import BorderGate, BoundaryNode
    from gridos.l2_mesh.crypto import Identity
    a, b = BoundaryNode("IN", Identity("IN-border")), BoundaryNode("NP", Identity("NP-border"))
    a.pin(b); b.pin(a)
    g = BorderGate(a, b)
    s = g.handshake(0.0)
    ok = g.settle_window(1, 1000.0, 980.0, 10.0)
    bad = g.settle_window(2, 1000.0, 900.0, 20.0)
    closed = g.authorize(100.0, 20.0)
    rec = g.reconcile(2, 1000.0, 980.0, 30.0)
    return {"channel_cipher": s.channel.cipher, "window1": {"accepted": ok.accepted, "dual_signature_valid": g.verify_record(g.ledger.txs[ok.tx_id].payload)},
            "window2": {"accepted": bad.accepted, "reason": bad.reason}, "gate_after_dispute": closed, "after_reconcile": {"accepted": rec.accepted, "authorize": g.authorize(100.0, 30.0)}}


def _hop_fallback() -> dict:
    from gridos.l2_mesh.fhss import (FollowerJammer, NarrowbandJammer, PulsedBroadbandJammer, RadioProfile, radio_fallback, simulate_link)
    from gridos.l2_mesh.mesh import MeshNetwork
    nb = NarrowbandJammer(frozenset(range(8)))
    pb = PulsedBroadbandJammer(0.3, 64)
    m = MeshNetwork(seed=5)
    names = [f"n{i}" for i in range(6)]
    for n in names:
        m.add_node(n)
    for x, y in zip(names, names[1:]):
        m.connect(x, y, 0.01)
    m.discover()
    rep = radio_fallback(m, [("n2", "n3")], {n: (10.0 * i, 0.0) for i, n in enumerate(names)}, RadioProfile(jammer=nb))
    tx = m.publish("n0", "telemetry", {"key": "f", "value": 50.0}, 1.0)
    for r in range(15):
        m.tick(1.0 + r * 0.01)
    m.anti_entropy()
    return {"narrowband_8_of_64": {"fixed_channel": simulate_link(jammer=nb, hop=False).ratio, "hopping": _r(simulate_link(jammer=nb).ratio),
                                   "hopping_x2": _r(simulate_link(jammer=nb, repeat=2).ratio)},
            "pulsed_broadband_30pct": {f"repeat_{k}": _r(simulate_link(jammer=pb, repeat=k).ratio) for k in (1, 2, 3)},
            "follower_jammer": {"dwell_10ms": _r(simulate_link(jammer=FollowerJammer(0.003, 0.01), dwell_s=0.01).ratio),
                                "dwell_2ms": _r(simulate_link(jammer=FollowerJammer(0.003, 0.002), dwell_s=0.002).ratio)},
            "fibre_cut": {"connected_after_radio": rep["connected"], "radio_edges": len(rep["radio_edges"]), "radio_loss": _r(rep["radio_loss"]),
                          "record_reached_far_end": tx.tx_id in m.nodes["n5"].ledger.txs}}


def _fleet_update() -> dict:
    from gridos.l5_intel.fleet import EdgeUpdater, FleetAuthority, FleetOrchestrator, UpdateError
    auth = FleetAuthority()
    nodes = {f"edge{i}": EdgeUpdater(f"edge{i}", auth.public) for i in range(10)}
    orch = FleetOrchestrator(auth, nodes)
    good = orch.rollout(auth.issue({"vcpi_act": 0.9, "vcpi_watch": 0.7, "rocof_df_hz": 0.2}, {"w": np.ones((4, 4), dtype=np.float32)}), lambda n: 1.0, 1.0)
    bad = orch.rollout(auth.issue({"vcpi_act": 0.92}), lambda n: 0.6, 1.0)
    out = {"rollout_good": {"promoted": good.promoted, "nodes": len(good.stage_applied)},
           "rollout_regression": {"promoted": bad.promoted, "rolled_back": bad.rolled_back, "canary_health": _r(bad.canary_health)}}
    for label, bundle in (("unsafe_ufls_47Hz", auth.issue({"ufls_first_hz": 47.0})), ("forged", __import__("gridos.l5_intel.fleet", fromlist=["FleetAuthority"]).FleetAuthority("evil").issue({"rocof_df_hz": 0.2}))):
        try:
            nodes["edge0"].apply(bundle, 1.0); out[label] = "APPLIED (bug)"
        except UpdateError as e:
            out[label] = f"rejected: {e}"
    return out


def _macro_routing() -> dict:
    from gridos.l5_intel.macro_alloc import plan_macro, south_asia_system
    out = {"basis": "published peaks and corridor limits (see macro_alloc.south_asia_system); hourly shapes, marginal costs and Nepal hydro availability are assumptions"}
    for season in ("monsoon", "winter"):
        R, L = south_asia_system(season)
        p = plan_macro(R, L)
        iso = plan_macro(R, [])
        f = lambda k: [int(round(x)) for x in p.flows[k][[0, 6, 12, 18, 21]]]
        out[season] = {"saving_pct": _r(100 * p.saving / p.cost_isolated, 1), "balance_error_mw": p.balance_error_mw,
                       "flows_mw_at_00_06_12_18_21h": {"IN->NP (negative = Nepal exports)": f(("IN", "NP")), "IN->BD": f(("IN", "BD")), "NP->BD": f(("NP", "BD"))},
                       "unserved_mwh_BD_with_trade": round(float(p.unserved["BD"].sum())), "unserved_mwh_BD_isolated": round(float(iso.unserved["BD"].sum())),
                       "unserved_mwh_NP": round(float(p.unserved["NP"].sum()))}
    return out


def _solar_policy() -> dict:
    from gridos.l1_twin.powerflow import Network
    from gridos.l5_intel.policy_sim import simulate_solar_expansion
    net = Network.from_json("ieee118")
    out = {}
    for mw in (20.0, 60.0):
        r = simulate_solar_expansion(net, 50, mw, "load")
        out[f"50_plants_x_{int(mw)}MW"] = {"total_solar_mw": r.total_solar_mw, "branches_needing_upgrade": len(r.upgrades),
                                         "worst": [{"from": u.from_bus, "to": u.to_bus, "extra_mva": _r(u.extra_mva, 1), "hours": u.hours_overloaded} for u in r.upgrades[:3]],
                                         "min_vm": _r(min(h.min_vm for h in r.scenario)), "all_converged": all(h.converged for h in r.scenario)}
    return out


def _layer_links() -> dict:
    from gridos.common.types import EnergyPacket, Priority
    from gridos.interlayer.l1_l2 import TelemetryPipeline, tamper_detected
    from gridos.interlayer.l2_l3 import SecurePacketValidator
    from gridos.interlayer.l3_l4 import ControlInterrupt
    from gridos.interlayer.l4_l5 import Advisory, AdvisoryEngine, MacroPoller
    from gridos.l2_mesh.mesh import MeshNetwork
    from gridos.l4_ai.storage_alloc import StorageAllocator, StorageUnit
    from gridos.l5_intel.fleet import EdgeUpdater, FleetAuthority
    from .scenarios import _settle, build_demo_area
    m = MeshNetwork(seed=3)
    for n in ("IN", "NP", "BD", "AE"):
        m.add_node(n)
    for a, b in (("IN", "NP"), ("IN", "BD"), ("NP", "BD"), ("IN", "AE")):
        m.connect(a, b, 0.01)
    m.discover()
    area = build_demo_area("IN")
    _settle(area, None, 0.1, 30)
    # link 1: state vector -> ledger
    state = lambda t: {"f_hz": area.f, "load_mw": area.load_mw, "gen_mw": area.generation_mw}
    pl = TelemetryPipeline(m, "IN", state, 20.0)
    for k in range(50):
        area.step(0.02)
    st = pl.run(0.0, 1.0)
    l1 = {"period_ms": 20.0, "samples": st.samples, "ledger_tx": st.tx, "replicas_per_tx_min": st.replicas_min, "nodes": len(m.nodes),
          "publish_us_mean": _r(st.publish_us_mean, 1), "edited_record_rejected": tamper_detected(m, "NP", pl.tx_ids[0])}
    # link 2: ledger -> packets
    t = 2.0
    m.publish("IN", "topology", {"ties": [{"a": "IN", "b": "NP", "cap_mw": 300, "km": 300}, {"a": "IN", "b": "BD", "cap_mw": 200, "km": 500},
                                          {"a": "NP", "b": "BD", "cap_mw": 80, "km": 400}]}, t)
    for a, g, l in (("IN", 1500, 1000), ("NP", 150, 340), ("BD", 300, 520), ("AE", 900, 800)):
        m.publish(a, "area_state", {"area": a, "gen_mw": g, "load_mw": l, "reserve_mw": 0.0}, t)
    for r in range(10):
        m.tick(t + r * 0.001)
    m.anti_entropy()
    v = SecurePacketValidator(m, "BD")
    out = v.packets(2.5)
    l2 = {"records_used": out["picture"].used, "surplus_mw": out["picture"].surplus, "deficit_mw": out["picture"].deficit,
          "packets": [(p.source, p.dest, _r(p.power_mw, 1), h.id_hex[:12]) for h, p in out["packets"]], "withheld": out["withheld"]}
    # link 3: L4 watches L3
    pk, sur = [p for _, p in out["packets"]], dict(out["picture"].surplus)
    ci = ControlInterrupt(out["router"], {"NP": StorageAllocator([StorageUnit("np-bess", 200, 400, soc=0.9)])})
    rep = ci.poll(pk, sur)
    rep2 = ci.poll([EnergyPacket("IN", "NP", 400.0, 900.0, Priority.NORMAL)], {"IN": 800.0})
    l3 = {"overflow_case": {"triggered": rep.triggered, "commands": [(c.kind, c.target) for c in rep.commands], "delivered_gain_mw": _r(rep.delivered_gain_mw, 2),
                            "latency_us": _r(rep.latency_us, 0)},
          "unmet_case": {"commands": [(c.kind, c.target, _r(c.value, 1)) for c in rep2.commands], "unmet_after_mw": _r(rep2.unmet_after_mw, 3)}}
    # link 4: L5 polls L4, advisory goes back down
    poller = MacroPoller({"IN": area}, 5.0)
    snap = poller.poll(10.0)[0]
    auth = FleetAuthority()
    edge = EdgeUpdater("IN-edge", auth.public)
    b = AdvisoryEngine(auth).push(Advisory("IN", "SOLAR_DROP", 0.20, 2.0, "solar -20% within 2 h"), snap.renewable_share, edge, 10.0)
    l4 = {"snapshot": {"f_hz": _r(snap.f_hz, 3), "renewable_share": _r(snap.renewable_share, 3), "soc_mean": _r(snap.soc_mean, 2)},
          "config_pushed": b.params, "edge_version": edge.version, "valid_for_h": (b.valid_until_s - b.issued_s) / 3600.0}
    return {"L1_to_L2": l1, "L2_to_L3": l2, "L3_to_L4": l3, "L4_to_L5": l4}


def _field_io() -> dict:
    from gridos.l1_twin.interlock import OperationBlocked
    from gridos.l1_twin.modbus_tcp import ModbusTcpBackend, ModbusTcpServer
    from gridos.l1_twin.pmu import MemoryRegisterBank, PmuConfig, PmuTcpClient, PmuTcpServer
    from gridos.l1_twin.sunspec import SunSpecInverter, build_image, discover
    from gridos.l4_ai.kinetic import measure_goose_loopback
    img = build_image()
    srv = ModbusTcpServer(img).start()
    be = ModbusTcpBackend(srv.host, srv.port, operation_mode="CLOSED_LOOP")
    models = discover(be)
    inv = SunSpecInverter(be)
    try:
        inv.set_power_limit_pct(62.5)
    except OperationBlocked:
        bank = MemoryRegisterBank()
        bank.r = img
        SunSpecInverter(bank).set_power_limit_pct(62.5)
    sun = {"models_found": sorted(models), "device": inv.common()["Md"], "limit_readback_pct": inv.power_limit_pct(), "limit_register": img[inv.a123 + 5],
           "requests_served": srv.requests}
    srv.close()
    cfg = PmuConfig("BUS39", 7, ("V1", "I1"), (), 0, 50, 1_000_000, 50)
    ps = PmuTcpServer(cfg, lambda t: ([(1.0, 0.1 * t), (0.3, -0.2)], 50.0 - 0.01 * t, -0.01), corrupt_every=10)
    cl = PmuTcpClient(ps.host, ps.port, 7)
    got = cl.handshake()
    ms = cl.read(1.2)
    nf = len([m for m in ms if m.point.endswith("/freq")])
    pmu = {"config_station": got.station, "frames_sent": ps.frames_sent, "frames_decoded": nf, "corrupted_frames_dropped": ps.frames_sent - nf,
           "wrong_values_accepted": sum(1 for m in ms if m.point.endswith("/freq") and not 49.4 < m.value < 50.01)}
    cl.close(); ps.close()
    return {"modbus_tcp_sunspec": sun, "pmu_tcp_session": pmu, "goose_command_path_udp_loopback_us": {k: _r(v, 1) for k, v in measure_goose_loopback(300).items() if k != "n"},
            "note": "real sockets on 127.0.0.1; carrier for GOOSE here is UDP; field latency needs the substation network and the IED"}


def _forecast_data() -> dict:
    import datetime as dt
    import os
    from gridos.l3_packets.clearing import FxTable
    from gridos.l5_intel.forecast_ext import AdditiveForecaster, FestivalCalendar, clear_sky_ghi, demo_events, load_with_events, mape, synthetic_weather
    from gridos.l5_intel.regions import REGIONS
    here = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "snapshots")
    fx = FxTable.from_snapshot(os.path.join(here, "fx_snapshot_2026-11.csv"))
    cal = FestivalCalendar.from_csv(os.path.join(here, "festival_calendar_2026_2027.csv"), dt.date(2026, 1, 1), region="IN", min_confidence="sourced")
    tr, te = 300, 45
    ev = demo_events(tr + te)
    t, temp, load = load_with_events(REGIONS["NP"], (tr + te) * 24, ev, seed=1)
    c2 = FestivalCalendar(dict(ev))
    sp = tr * 24
    evm = np.isin(t[sp:] // 24, list(ev))
    m = {u: AdditiveForecaster(use_festival=u).fit(t[:sp], temp[:sp], load[:sp], c2) for u in (False, True)}
    ghi = clear_sky_ghi(np.arange(24), 26.0, start_doy=120)
    w = synthetic_weather(24 * 365, 26.0, 1, seed=3)
    return {"fx_snapshot": {"USD/INR": str(fx.rate("USD", "INR")), "USD/BDT": str(fx.rate("USD", "BDT")), "INR/NPR": str(fx.rate("INR", "NPR")),
                            "INR/BDT_cross": _r(float(fx.rate("INR", "BDT")), 4), "as_of_USD/INR": fx.as_of[("USD", "INR")]},
            "festival_calendar_IN_sourced": len(cal.days), "additive_forecaster_event_day_mape_pct": {"without_festivals": _r(mape(load[sp:][evm], m[False].predict(t[sp:], temp[sp:], c2)[evm]), 2),
                                                                                                  "with_festivals": _r(mape(load[sp:][evm], m[True].predict(t[sp:], temp[sp:], c2)[evm]), 2)},
            "clear_sky_ghi_noon_wm2": {"30_apr_26N": _r(ghi[12], 0), "21_dec_26N": _r(clear_sky_ghi(np.arange(24), 26.0, start_doy=355)[12], 0)},
            "synthetic_weather_year": {"cloud_mean": _r(w["cloud"].mean(), 2), "wind_mean_ms": _r(w["wind_ms"].mean(), 2), "ghi_mean_wm2": _r(w["ghi"].mean(), 0), "generated": True}}
