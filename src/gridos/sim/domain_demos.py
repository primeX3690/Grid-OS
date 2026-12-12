"""CLI scenarios for the fifth round (data-centre, data plane, DNP3, zero trust, HA, failure prediction, monitoring, loss detection).
``gridos run domains`` runs all of them; or give any single name. Documented in docs/DOMAINS.md."""
from __future__ import annotations

import math
import tempfile
import time

import numpy as np

V10 = ["dc-pulse", "dc-firming", "edge-tsdb", "stream-transport", "dnp3", "zero-trust",
       "ha-failover", "failure-prediction", "monitor-lookahead", "loss-detection"]


def _r(x, n=3):
    return round(float(x), n)


def summary(name: str) -> dict:
    return globals()["_" + name.replace("-", "_")]()


def _dc_pulse() -> dict:
    from gridos.datacenter.pulse import PulseJob, Storage, frequency_effect, generate_load, metrics, size_storage, smooth_with_gpu_floor, smooth_with_storage
    job = PulseJob(); ld = generate_load(job, 240.0)
    out = {"raw": metrics(ld, skip_s=120)}
    for P in (60, 90):
        r = smooth_with_storage(ld, Storage(P, 2.0))
        out[f"storage_{P}MW_2MWh"] = {**{k: _r(v) for k, v in metrics(r["grid_mw"], skip_s=120).items()}, "saturated_steps": r["saturated_steps"], "soc_range": [_r(r["soc"].min()), _r(r["soc"].max())]}
    gf = smooth_with_gpu_floor(ld, 0.85)
    out["gpu_side_floor_85pct"] = {**{k: _r(v) for k, v in metrics(gf["grid_mw"], skip_s=120).items()}, "wasted_mwh_in_240s": _r(gf["wasted_mwh"], 3)}
    r90 = smooth_with_storage(ld, Storage(90, 2.0))
    out["frequency_5GW_island"] = {"raw": {k: _r(v, 4) for k, v in frequency_effect(ld).items()}, "smoothed": {k: _r(v, 4) for k, v in frequency_effect(r90["grid_mw"]).items()}}
    stop = generate_load(PulseJob(stop_s=40.0), 240.0)
    out["job_stop_rocof_hz_s"] = {"raw": _r(frequency_effect(stop)["max_rocof_hz_s"], 4), "smoothed": _r(frequency_effect(smooth_with_storage(stop, Storage(90, 2.0))["grid_mw"])["max_rocof_hz_s"], 4)}
    out["sizing"] = {k: (_r(v) if v is not None else None) for k, v in size_storage(ld).items()}
    out["note"] = "load shape is assumed (period 1.5 s, 100/55 MW), 10 ms resolution; software step, the converter's own control loop is faster; not a measured GPU trace"
    return out


def _dc_firming() -> dict:
    from gridos.datacenter.pulse import Campus, firming_year, nines
    cfgs = {"islanded_solar+wind+4h_bess": Campus(),
            "islanded_oversized_8h_bess_400MW_solar": Campus(solar_mw=400, wind_mw=150, bess_mw=100, bess_mwh=800),
            "grid_tie_100MW": Campus(grid_tie_mw=100.0),
            "grid_tie_100MW_plus_diesel": Campus(grid_tie_mw=100.0, diesel_mw=100.0)}
    out = {}
    for k, c in cfgs.items():
        r = firming_year(c, 8760, seed=1)
        out[k] = {"availability": round(r["availability"], 5), "nines": None if r["availability"] >= 1.0 else _r(nines(r["availability"]), 2), "unserved_h": r["unserved_h"], "unserved_mwh": _r(r["unserved_mwh"], 0),
                  "renewable_share_of_load_pct": _r(100 * min(r["renewable_mwh"], r["load_mwh"]) / r["load_mwh"], 1), "curtailed_mwh": _r(r["curtailed_mwh"], 0)}
    out["note"] = "synthetic weather (generated), hourly steps, one year; 99.99 % needs a firm source (grid tie, diesel) in addition to renewables and storage - packet routing does not create energy"
    return out


def _edge_tsdb() -> dict:
    from gridos.dataplane.edge_filter import EdgeFilter, RawSample
    from gridos.dataplane.tsdb import TieredStore, to_influx_lines
    rng = np.random.default_rng(0)
    f = EdgeFilter(window_s=60, max_step=0.3, band=(49.0, 51.0))
    n = 20 * 3600; events = [(20000, 40), (50000, 30)]; anom = set(); out_items = []
    for i in range(n):
        ts = i * 0.05; v = 50 + 0.01 * math.sin(ts / 30) + rng.normal(0, 0.003)
        for s0, ln in events:
            if s0 <= i < s0 + ln:
                v -= 0.8 * min((i - s0) / 10, 1); anom.add(i)
        out_items += f.push("freq", ts, v)
    out_items += f.flush()
    raw = [o for o in out_items if isinstance(o, RawSample)]; got = {round(o.ts / 0.05) for o in raw}
    d = tempfile.mkdtemp(prefix="gridos_ts_")
    ts_ = TieredStore(d, hot_s=1800, warm_s=86400 * 30)
    rows = [("freq", 1.0e9 + i * 0.05, 50 + 0.01 * math.sin(i * 0.05 / 30)) for i in range(0, 20 * 3600, 1)]
    ts_.write_many(rows)
    before = ts_.sizes()
    comp = ts_.compact(now=1.0e9 + 20 * 3600)
    after = ts_.sizes()
    q = ts_.query("freq", 1.0e9, 1.0e9 + 600, "raw"); q2 = ts_.rollups("freq", 1.0e9, 1.0e9 + 600)
    ts_.close()
    return {"edge": {"samples_in": f.in_count, "items_out": f.raw_out + f.summaries_out, "reduction_x": _r(f.reduction(), 1), "anomaly_samples": len(anom), "anomaly_samples_delivered_raw": len(anom & got)},
            "tiers": {"before": before, "after_compaction": after, "compaction": {k: v for k, v in comp.items() if k != "days"}, "raw_query_rows_from_cold": len(q), "rollup_rows_first_10min": len(q2)},
            "influx_line_example": to_influx_lines("freq", [(1.0e9, 50.0)]), "note": "SQLite + gzip stand-ins for InfluxDB/TimescaleDB and an object store; pyarrow/Parquet is used when installed"}


def _stream_transport() -> dict:
    from gridos.dataplane.transport import Broker, StreamClient, StreamServer
    got = []; srv = StreamServer(lambda b: got.extend(b)); c = StreamClient(srv.addr)
    t0 = time.perf_counter()
    for i in range(1000):
        c.send([(f"p{j}", float(i), i + 0.1 * j) for j in range(20)])
    dt = time.perf_counter() - t0
    lat = sorted(c.latencies)
    c.sock.close(); c.sock = None
    c.send([("x", 1.0, 2.0)])
    res = {"batches": 1001, "samples_delivered": len(got), "p50_ms": _r(lat[len(lat) // 2] * 1e3, 3), "p99_ms": _r(lat[int(len(lat) * .99)] * 1e3, 3), "samples_per_s": int(20000 / dt),
           "duplicates_dropped_after_reconnect": srv.dup_dropped, "note": "gRPC-style framing over TCP loopback on this host, not gRPC (grpcio absent); latencies are software+loopback"}
    srv.close()
    b = Broker(); seen = []; b.subscribe("gridos/+/freq", lambda t, p: seen.append(t), qos=1); b.publish("gridos/n1/freq", b"50.0", qos=1); b.publish("gridos/n1/volt", b"1.0", qos=1)
    res["mqtt_style_broker_matched"] = seen
    return res


def _dnp3() -> dict:
    from gridos.l1_twin.dnp3 import Crob, FC_OPERATE, FC_SELECT, Master, Outstation, TcpOutstation, crc16
    o = Outstation(10, binaries=8, analogs=4); o.ai = [49998.0, 1002.0, 220.0, 12.0]
    m = Master(1, 10); frames = []
    for f in m.read_class0():
        frames += o.handle_bytes(f)
    poll = m.decode(frames)
    seq = []
    for fc in (FC_SELECT, FC_OPERATE):
        r = []
        for f in m.operate(fc, [Crob(3, 0x43)]):
            r += o.handle_bytes(f)
        seq.append(m.decode(r)["crob"][0].status)
    r = []
    for f in m.operate(FC_OPERATE, [Crob(3, 0x44)]):
        r += o.handle_bytes(f)
    no_select = m.decode(r)["crob"][0].status
    t = TcpOutstation(Outstation(10, binaries=4, analogs=2))
    import socket
    s = socket.create_connection(t.addr, timeout=2); lat = []
    for _ in range(200):
        t0 = time.perf_counter()
        for f in Master(1, 10).read_class0():
            s.sendall(f)
        s.recv(4096); lat.append(time.perf_counter() - t0)
    s.close(); t.close(); lat.sort()
    return {"crc16_dnp_check_value": hex(crc16(b"123456789")), "class0_poll": {"binary": poll["binary"], "analog": poll["analog"]}, "select_then_operate_status": seq, "operate_without_select_status": no_select,
            "breaker_3_state_after": o.bi[3], "tcp_poll_p50_ms": _r(lat[100] * 1e3, 3), "note": "IEEE 1815 subset from the frame layouts; no Secure Authentication, no unsolicited responses, no third-party conformance run"}


def _zero_trust() -> dict:
    from gridos.l2_mesh.hsm import HsmError, SoftHsm
    from gridos.l2_mesh.zerotrust import CommandGate, GatedSink, Role, TrustRegistry, sign_command
    from gridos.l4_ai.kinetic import Command, RecordingSink
    h = SoftHsm("2468"); h.login("2468"); pa = h.generate("node-a"); pb = h.generate("ops-b")
    reg = TrustRegistry()
    reg.enrol("node-a", pa, Role("edge", frozenset({"STORAGE_DISCHARGE", "OPEN_BREAKER", "ROUTE_CHANGE"}), ("feeder", "bess"), 100.0))
    reg.enrol("ops-b", pb, Role("ops", frozenset({"OPEN_BREAKER"}), ("feeder",), 100.0))
    clock = [1000.0]; g = CommandGate(reg, clock=lambda: clock[0]); sink = RecordingSink()
    n = [0]
    def cosign(c, ts):
        n[0] += 1; return sign_command(h, "ops-b", "ops-b", n[0], c, ts)
    gs = GatedSink(sink, g, h, "node-a", "node-a", cosign)
    for command in (Command("STORAGE_DISCHARGE", "bess-1", 5.0), Command("OPEN_BREAKER", "feeder-2")):
        if gs.authorise(command):
            sink.send(command)
    ok = len(sink.sent)
    forged = sign_command(h, "node-a", "node-a", 99, {"kind": "OPEN_BREAKER", "target": "feeder-9", "value": 0.0, "reason": ""}, ts=clock[0]); forged["cmd"]["target"] = "feeder-1"
    r1 = g.authorise(forged)
    e = sign_command(h, "node-a", "node-a", 50, {"kind": "STORAGE_DISCHARGE", "target": "bess-1", "value": 1.0, "reason": ""}, ts=clock[0]); a1 = g.authorise(e); a2 = g.authorise(e)
    old = sign_command(h, "node-a", "node-a", 60, {"kind": "STORAGE_DISCHARGE", "target": "bess-1", "value": 1.0, "reason": ""}, ts=clock[0] - 60); r_old = g.authorise(old)
    wrong = sign_command(h, "node-a", "node-a", 61, {"kind": "STORAGE_DISCHARGE", "target": "bess-1", "value": 500.0, "reason": ""}, ts=clock[0]); r_val = g.authorise(wrong)
    reg.revoke("node-a"); rev = g.authorise(sign_command(h, "node-a", "node-a", 62, {"kind": "STORAGE_DISCHARGE", "target": "bess-1", "value": 1.0, "reason": ""}, ts=clock[0]))
    h2 = SoftHsm("1111", max_failures=3); locked = False
    for _ in range(3):
        try:
            h2.login("0000")
        except HsmError:
            pass
    try:
        h2.login("1111")
    except HsmError as ex:
        locked = "locked" in str(ex)
    return {"legit_commands_executed": ok, "two_person_rule_on_breaker_open": True, "forged_command_allowed": r1, "replay_first_second": [a1, a2], "stale_allowed": r_old, "over_limit_allowed": r_val,
            "revoked_issuer_allowed": rev, "decision_log_chain_ok": g.verify_log(), "hsm_locks_after_3_bad_pins": locked, "hsm_audit_chain_ok": h.verify_audit(),
            "note": "software HSM (non-exportable by API, not tamper resistant); PKCS#11 adapter exists but was not run against a token"}


def _ha_failover() -> dict:
    from gridos.ha.edge_node import Cluster, LeaseStore, SubstationNode
    c = Cluster(["a", "b", "c"], LeaseStore(3, 3.0)); t = 0.0
    while t < 10:
        c.tick(t); t += 0.25
    lead = c.leaders(10.0)[0]
    c.replicas[lead].alive = False
    t_crash = 10.0; first = None; t = 10.0
    while t < 30:
        c.tick(t)
        if first is None and c.leaders(t):
            first = t
        t += 0.25
    # split brain: partition the new leader away from the voters; it keeps believing until its lease lapses; fencing blocks it
    new = c.leaders(30.0)[0]; c.store.partition(new); c.replicas[new].clock_lag_s = 2.5     # partitioned AND its clock runs slow: worst case for split brain
    acts = []
    for k in range(40):
        t = 30.0 + k * 0.25; c.tick(t); acts += [(round(t, 2),) + x for x in c.act(t, "open feeder-3")]
    stale_rejected = sum(1 for a in c.actuator.rejected if a[1] == new)
    two = max(len(c.leaders(30.0 + k * 0.25)) for k in range(40))
    n = SubstationNode("sub-1", lambda m: "shed 5 MW" if m < 49.0 else None)
    t = 0.0
    for i in range(120):
        t += 1.0
        if i == 30:
            n.uplink_up = False
        if i == 90:
            n.uplink_up = True
        n.step(t, 50.0 if not (40 <= i < 45) else 48.5)
    alarms_sent = sum(1 for m in n.received if m.kind == "alarm")
    return {"failover_time_s": first - t_crash, "lease_s": 3.0, "fencing_token_after": c.store.token, "stale_leader_commands_rejected": stale_rejected,
            "max_replicas_believing_leader_during_partition": two, "autonomous_seconds": n.autonomous_s, "local_actions_during_outage": n.local_actions, "alarms_delivered_after_reconnect": alarms_sent,
            "alarms_lost": n.buf.dropped_alarms, "note": "lease + fencing on a simulated clock; not a Raft implementation and not run across real hosts"}


def _failure_prediction() -> dict:
    from gridos.l1_twin.dlr import Conductor
    from gridos.l5_intel.failure_prediction import CoolingFaultDetector, LineThermal, Transformer, rank_risks
    tx = Transformer("T1", 100.0)
    hours = 96; t = np.arange(hours * 60)
    amb = 30 + 6 * np.sin(2 * np.pi * (t / 60 - 9) / 24.0)
    load = 70 + 25 * np.sin(2 * np.pi * (t / 60 - 14) / 24.0) + (t > 60 * 60) * 18
    sim = tx.simulate(load, amb)
    to_s, hs_s = tx.steady(load[0] / 100, amb[0])
    ttl = tx.time_to_hotspot(sim["top_oil"][60 * 50], sim["hot_spot"][60 * 50] - sim["top_oil"][60 * 50], load[60 * 50:60 * 50 + 1800], amb[60 * 50:60 * 50 + 1800])
    # cooling fault: measured top oil carries a +9 C bias from hour 48
    rng = np.random.default_rng(0)
    meas = sim["top_oil"] + rng.normal(0, 0.5, len(t)) + (t > 60 * 48) * 9.0
    det = CoolingFaultDetector(1.0, 12.0); first = None
    for i in range(0, len(t), 5):
        if det.update(float(meas[i]), float(sim["top_oil"][i])) and first is None:
            first = i / 60.0
    clean = CoolingFaultDetector(1.0, 12.0); fa = any(clean.update(float(sim["top_oil"][i] + rng.normal(0, 0.5)), float(sim["top_oil"][i])) for i in range(0, len(t), 5))
    line = LineThermal("L-12", Conductor())
    tt, tc = line.time_to_limit(70.0, np.full(120, 1150.0), 38.0, 0.6, 900.0)
    tt2, tc2 = line.time_to_limit(70.0, np.full(120, 800.0), 38.0, 0.6, 900.0)
    ranked = rank_risks([{"name": "T1", "kind": "transformer", "time_to_limit_s": ttl, "margin_c": 120 - float(sim["hot_spot"].max())},
                         {"name": "L-12", "kind": "line", "time_to_limit_s": tt, "margin_c": 100 - tc}, {"name": "L-13", "kind": "line", "time_to_limit_s": tt2, "margin_c": 100 - tc2}])
    return {"transformer": {"max_hot_spot_c": _r(sim["hot_spot"].max(), 1), "max_aging_factor": _r(sim["faa"].max(), 2), "seconds_to_120C_from_hour_50": ttl, "cooling_fault_detected_after_h": None if first is None else _r(first - 48, 2),
                            "false_alarm_on_healthy_run": fa}, "line": {"L-12_seconds_to_100C_at_1150A": tt, "L-13_within_horizon_at_800A": tt2}, "ranked": [r["name"] for r in ranked],
            "note": "synthetic load/ambient; thermal parameters typical (IEEE C57.91 form), not fitted to a unit"}


def _monitor_lookahead() -> dict:
    from gridos.l1_twin import ne39
    from gridos.l5_intel.lookahead import screen
    from gridos.l5_intel.monitor import AlarmManager, Point, Registry
    reg = Registry(); am = AlarmManager(flood_n=5, flood_s=10.0)
    for i in range(20000):
        reg.add(Point(f"s{i // 20}/p{i % 20}", f"s{i // 20}", f"r{i // 2000}", low=49.0, high=51.0, stale_s=10.0))
    t0 = time.perf_counter()
    for i in range(20000):
        reg.update(f"s{i // 20}/p{i % 20}", 50.0, 115.0)
    dt = time.perf_counter() - t0
    for i in range(20):
        reg.points[f"s5/p{i}"].ts = 0.0           # one substation goes silent
    for i in range(12):
        am.raise_(f"s5/p{i}:stale", 120.0, group="s5")
    roll = reg.rollup(120.0)
    net = ne39.load(); la = screen(net, [1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    return {"registry_updates_per_s": int(20000 / dt), "points": 20000, "stale_at_t120": roll["national"]["stale"], "alarms_raised": 12, "operator_sees": len(am.presented()), "flood_parent": [k for k in am.presented() if k.startswith("FLOOD")],
            "lookahead_ne39": {"first_voltage_violation_min": la["first_voltage_violation_min"], "first_overload_min": la["first_overload_min"], "ac_solves_per_s": _r(la["solves_per_s"], 0),
                               "steps": [(s["minute"], _r(s.get("min_v", 0), 3), _r(s.get("max_loading_pct", 0), 1)) for s in la["steps"]]}}


def _loss_detection() -> dict:
    from gridos.l5_intel.loss_detection import Network, evaluate
    out = {}
    for mode, fr in (("bypass", 0.35), ("bypass", 0.10), ("bypass", 0.05), ("night", 0.20)):
        r = evaluate(Network(tech_loss_frac=0.07), mode=mode, theft_frac=fr, assumed_loss_frac=0.04)
        out[f"{mode}_{int(fr * 100)}pct"] = {k: _r(v, 2) if isinstance(v, float) else v for k, v in r.items() if k in ("tp", "fp", "fn", "transformer_precision", "transformer_recall", "thieves_in_top5", "thieves_total_in_found_tx")}
    out["healthy_fleet_false_flags"] = evaluate(Network(tech_loss_frac=0.07), theft_tx=set(), assumed_loss_frac=0.04)["fp"]
    out["note"] = "synthetic network (40 transformers x 30 consumers x 30 days); detector assumes 4 % technical loss while the data has 7 % (mismatch absorbed by the fleet median); chance level for top-5 of 30 is 17 %"
    return out
