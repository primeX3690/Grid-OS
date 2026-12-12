"""End-to-end run of the V4 reference architecture: one pass through all five layers with real modules, printing what each layer decided and how long it took.

    gridos v4-demo

L1  four protocols -> canonical samples -> zonal twin (balance check) -> gated DER command
L4  fast reflex tier (frequency trip) | operational tier (state estimation + AC-OPF on IEEE-14) | planning tier (acknowledged advisory targets)
L2  fast-path DID/HMAC authentication, slow-path DAG settlement, jurisdiction-isolated data transfer
L3  cells + HVDC schedule on IEEE-30 under thermal limits, referee-checked with AC power flow
L5  CIM-style document, consent-based exchange, advisory-only forecast
"""
from __future__ import annotations

import copy
import time

import numpy as np

from gridos.l1_twin import iec104 as i4
from gridos.l1_twin.pal import CommandGate, Iec104Adapter, PointMap
from gridos.l1_twin.powerflow import BR_STATUS, F_BUS, PMAX, PMIN, QMAX, QMIN, T_BUS, VMAX, VMIN, Network, _idx, ac_power_flow
from gridos.l1_twin.zone_twin import Der, Feeder, ZonalTwin
from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.dag import DagLedger
from gridos.l2_mesh.did_zkp import DidRegistry, did_of, issue_credential
from gridos.l2_mesh.dualpath import DeviceClient, DualPlane, FastPath, SlowPath
from gridos.l2_mesh.jurisdiction import Classification, DataVault, Rule
from gridos.l3_packets.cells import Interconnector, partition_cells, schedule_hvdc
from gridos.l4_ai.acopf import QUAD_COST_IEEE14, solve_acopf, verify
from gridos.l4_ai.state_estimation import Estimator, full_measurement_set
from gridos.l4_ai.tiers import Reflex, Setpoint, Tier, TieredController
from gridos.l5_intel.advisory import Acknowledgement, ForecastAdvisory, acknowledge, sign_advisory, to_planning_targets
from gridos.l5_intel.cim import CimRegistry, MarketDocument, Participant, TimeSeries
from gridos.l5_intel.consent import Consent, ConsentLedger


def under_frequency_reflex(m):
    """FAST tier: pure function of one local measurement."""
    if m is not None and m["f_hz"] < 47.5:
        return Reflex("TRIP", "gen-7", "under-frequency 47.5 Hz")
    return None


def case14_matpower() -> Network:
    n = Network.from_json("ieee14")
    n.bus[:, VMAX], n.bus[:, VMIN] = 1.06, 0.94
    for k, (pmx, qmx, qmn) in enumerate([(332.4, 10, 0), (140, 50, -40), (100, 40, 0), (100, 24, -6), (100, 24, -6)]):
        n.gen[k, PMAX], n.gen[k, PMIN], n.gen[k, QMAX], n.gen[k, QMIN] = pmx, 0, qmx, qmn
    return n


def cells_scenario():
    base = Network.from_json("ieee30")
    cells = partition_cells(base, 3)
    ix = _idx(base)
    net, links = copy.deepcopy(base), []
    for j in (38, 34):
        net.branch[j, BR_STATUS] = 0
        links.append(Interconnector(f"HVDC-{j}", "HVDC", ix[int(base.branch[j, F_BUS])], ix[int(base.branch[j, T_BUS])], cap_mw=60.0))
    pf = ac_power_flow(net)
    S = np.maximum(np.hypot(pf.p_from, pf.q_from), np.hypot(pf.p_to, pf.q_to))
    limits = np.maximum(1.15 * S, 15.0) * (net.branch[:, BR_STATUS] > 0)
    price = {b: (30.0 if b in cells[0].buses else 60.0) for b in range(net.n)}
    return net, cells, links, limits, price


def run_v4() -> dict:
    out: dict = {}
    DE, FR = "10YDE-VE-------2", "10YFR-RTE------C"

    # ---------------- L1: protocol-agnostic telemetry -> twin -> gated command ----------------
    pmap = PointMap.from_json("""{"points": [
      {"id": "tr.p", "kind": "analog", "lo": -9999, "hi": 9999, "bindings": {"iec104": {"ioa": 1}}},
      {"id": "f1.p", "kind": "analog", "lo": -9999, "hi": 9999, "bindings": {"iec104": {"ioa": 2}}},
      {"id": "f2.p", "kind": "analog", "lo": -9999, "hi": 9999, "bindings": {"iec104": {"ioa": 3}}},
      {"id": "d1.p", "kind": "analog", "writable": true, "cmd_lo": 0, "cmd_hi": 100, "bindings": {"iec104": {"ioa": 4}}},
      {"id": "d1.q", "kind": "analog", "writable": true, "cmd_lo": -60, "cmd_hi": 60, "bindings": {"iec104": {"ioa": 5}}}]}""")
    twin = ZonalTwin("tr.p", [Feeder("F1", "f1.p"), Feeder("F2", "f2.p")], [Der("d1", "d1.p", "d1.q", 100.0)], CommandGate.for_simulation(pmap))
    ad = Iec104Adapter(pmap)
    twin.ingest(ad.decode(i4.Asdu(i4.M_ME_NC_1, 3, 1, [i4.InfoObject(1, 1000.0), i4.InfoObject(2, 610.0), i4.InfoObject(3, 395.0)]), 0.0))
    cmds = twin.der_request("d1", 80.0, 40.0, now=1.0)
    out["L1"] = {"balance": {k: v for k, v in twin.balance_check(1.0).items() if k != "suspects"}, "der_commands": [(c.point, round(float(c.value), 3)) for c in cmds]}

    # ---------------- L4: three tiers ----------------
    net14 = case14_matpower()
    pf14 = ac_power_flow(net14)
    est = Estimator(net14)
    ms = full_measurement_set(net14, pf14.v, rng=np.random.default_rng(7))
    tc = TieredController()
    h_fast = tc.register(Tier.FAST, "FREQ", under_frequency_reflex, 0.002)

    def se(snapshot):
        r = est.estimate(ms)
        return Setpoint("est_vmin_pu", float(r.vm.min()), "pu", 2.0)

    def opf(snapshot):
        r = solve_acopf(net14, QUAD_COST_IEEE14)
        return Setpoint("opf_cost_eur_per_h", float(r.cost), "EUR/h", 2.0)

    h_se = tc.register(Tier.OPERATIONAL, "STATE_ESTIMATION", se, 0.5, "state_estimation")
    h_opf = tc.register(Tier.OPERATIONAL, "ACOPF", opf, 1.0, "acopf")
    tc._invoke(h_se, {}); tc._invoke(h_opf, {})
    for f in (50.0, 49.9, 47.4):
        tc._invoke(h_fast, {"f_hz": f})
    opf_res = solve_acopf(net14, QUAD_COST_IEEE14)
    out["L4"] = {"tiers": {k: {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()} for k, v in tc.report().items()},
                 "reflexes": [a.reason for t, a, _ in tc.actions if t is Tier.FAST], "acopf_cost": round(opf_res.cost, 2), "acopf_verified_mismatch_mw": float(verify(net14, opf_res).max_mismatch_mw)}

    # ---------------- L2: fast path + slow path + jurisdictions ----------------
    reg, gw, ca, dev = DidRegistry(), Identity("gw"), Identity("ca"), Identity("inverter-9")
    for i in (gw, ca, dev):
        reg.register(i)
    cred = issue_credential(ca, did_of(dev.public), {"scopes": ["telemetry", "setpoint"]}, 0.0, 1e6, "cred-9")
    fp = FastPath(gw, reg)
    cl = DeviceClient(dev, cred, gw.public)
    t0 = time.perf_counter(); cl.finish(fp.accept(cl.hello(), 10.0)); hs = time.perf_counter() - t0
    ledger = DagLedger()
    plane = DualPlane(fp, SlowPath(ledger, gw, window_s=2.0))
    for i in range(200):
        plane.handle(cl.did, cl.seal("telemetry", f"p={i}".encode()), 11.0 + i * 0.01)
    settled = plane.slow.flush(14.0)
    vault = DataVault(b"K" * 32, ["IN", "EU"], [Rule("IN", "EU", Classification.PERSONAL, "aggregate", "AGR-1", time.time() + 3.15e7, k_min=5)])
    for i in range(10):
        vault.put("IN", f"m{i}", {"meter_id": f"M{i}", "kwh": 5.0 + i}, Classification.PERSONAL)
    agg = vault.transfer("IN", "EU", [f"m{i}" for i in range(10)], "regional adequacy")
    out["L2"] = {"fast_handshake_ms": round(hs * 1e3, 2), "fast_p99_ms": round(plane.p99_s() * 1e3, 3), "settled_txs": len(settled), "signature_checks_for_settlement": ledger.stats["sigs_verified"],
                 "cross_border": agg["data"], "audit_ok": vault.audit.verify()}

    # ---------------- L3: cells + HVDC under thermal limits ----------------
    net30, cells, links, limits, price = cells_scenario()
    s = schedule_hvdc(net30, links, limits, price)
    out["L3"] = {"cells": [{"id": c.id, "buses": len(c.buses), "net_mw": round(c.net_mw, 1)} for c in cells], "hvdc_setpoints_mw": {k: round(v, 2) for k, v in s.setpoints_mw.items()},
                 "value_eur_per_h": round(s.objective_eur_per_h, 1), "ac_max_loading": round(s.ac["max_branch_loading"], 4), "refinements": s.ac["refinements"]}

    # ---------------- L5: exchange, not control ----------------
    registry = CimRegistry()
    de, fr = Identity("de-tso"), Identity("fr-tso")
    registry.register_participant(DE, de); registry.register_participant(FR, fr)
    flow = tuple((i + 1, round(abs(sum(s.setpoints_mw.values())) + i, 2)) for i in range(4))
    registry.publish(MarketDocument("XB-FLOW-1", 1, "A11", "2026-11-23T00:00Z", Participant(DE), Participant(FR), "2026-11-24T00:00Z", "2026-11-24T01:00Z",
                                    (TimeSeries("TS1", "A01", DE, FR, "MAW", "PT15M", flow),)), de)
    led = ConsentLedger(registry)
    led.grant(Consent("C1", DE, FR, ("congestion-forecast",), ("A11",), (DE,), ("quantities", "period"), 0.0, 1e9), de)
    view = led.fetch(FR, "XB-FLOW-1", "congestion-forecast", 5.0)
    l5, op = Identity("l5"), Identity("operator")
    adv = sign_advisory(ForecastAdvisory("ADV-7", "RE_FORECAST", "North", 2.0, (180.0, 220.0, 900.0), "xgboost", 0.0, 1e9, "l5"), l5)
    plan = to_planning_targets(adv, acknowledge(Acknowledgement("ADV-7", "operator", ("North",), 300.0, 1e9), op), l5.public, op.public, 10.0)
    out["L5"] = {"registry_chain_ok": registry.verify_chain(), "consented_view_fields": sorted(view), "consent_audit_ok": led.audit_ok(), "planning_targets": plan.targets}
    return out
