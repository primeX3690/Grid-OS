#!/usr/bin/env python
"""Per-tick execution-time audit. Measures how long one control/simulation step takes in every hot path and compares it with the 0.5 s cycle budget.

    python tools/tick_profile.py              # table + JSON to outputs/tick_profile.json
    python tools/tick_profile.py --budget-ms 500 --fail-over 0.5      # exit 1 if any probe's p95 uses more than 50 % of the budget

Numbers are wall-clock on THIS machine (CPython, one core, no real-time scheduler): they rank the paths and show headroom, they are not a latency guarantee for a field device
(see docs/BAREMETAL.md for what a real-time target needs). Every probe is warmed up first and uses fixed seeds, so two runs differ only by machine noise.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _time(fn, n: int, warm: int = 3) -> dict:
    for _ in range(warm):
        fn()
    xs = []
    for _ in range(n):
        t0 = time.perf_counter_ns(); fn(); xs.append((time.perf_counter_ns() - t0) / 1e6)
    xs.sort()
    return {"n": n, "p50_ms": xs[len(xs) // 2], "p95_ms": xs[min(int(len(xs) * 0.95), len(xs) - 1)], "max_ms": xs[-1], "mean_ms": statistics.fmean(xs)}


def probes() -> dict:
    import numpy as np
    from gridos.sim import scenarios as S
    from gridos.l4_ai.edge_agent import EdgeAgent
    out: dict = {}

    a = S.build_demo_area(); a.generators[2].online = False; a.generators[2].p = 0.0
    agent = EdgeAgent(a); S._settle(a, agent, 0.05, 2.0)

    def area_step():
        agent.step(0.05); a.step(0.05)
    out["edge_agent+area step (dt 50 ms)"] = (area_step, 400, 0.05 * 1000)
    out["edge_agent+area, one 0.5 s cycle (10 steps)"] = (lambda: [area_step() for _ in range(10)], 60, 500.0)

    from gridos.l4_ai.safe_mode import SafeModeSupervisor, SensorGuard, SensorSpec
    sup = SafeModeSupervisor({"frequency": SensorGuard("frequency", SensorSpec(40, 70, 10.0), min_valid=2), "voltage": SensorGuard("voltage", SensorSpec(0, 1.6, 2.0), min_valid=2)})
    tt = [0.0]

    def sup_step():
        tt[0] += 0.05; sup.step(tt[0], {"frequency": {"a": 50.0, "b": 50.001, "c": 49.999}, "voltage": {"a": 1.0, "b": 1.0, "c": 1.01}}, voltage_pu=1.0)
    out["safe-mode supervisor step"] = (sup_step, 2000, 50.0)

    from gridos.l1_twin.powerflow import Network, ac_power_flow
    for case in ("ieee30", "ieee118"):
        net = Network.from_json(case)
        out[f"AC power flow {case}"] = ((lambda net=net: ac_power_flow(net)), 15, 500.0)
    from gridos.l1_twin import ne39
    n39 = ne39.load(); out["AC power flow New England 39-bus"] = ((lambda: ac_power_flow(n39)), 25, 500.0)

    from gridos.l5_intel.fdi import DcEstimator, dc_model
    H, _, _, _ = dc_model(n39); z = np.random.default_rng(0).normal(0, 0.1, H.shape[0]); E = DcEstimator(H, np.full(H.shape[0], 0.01))
    out["state estimation + bad-data test (39-bus)"] = ((lambda: E.detect_and_remove(z)), 40, 500.0)

    from gridos.dataplane.ingest_gateway import IngestGateway, Reading
    gw = IngestGateway(); k = [0.0]

    def push():
        k[0] += 1.0; gw.push(Reading("p", k[0], 5.0, "kW"), k[0])
    out["ingest gateway push (1 reading)"] = (push, 3000, 50.0)

    from gridos.l2_mesh.hsm import SoftHsm
    from gridos.l2_mesh.zerotrust import CommandGate, Role, TrustRegistry, sign_command
    h = SoftHsm("p"); h.login("p"); pub = h.generate("a"); reg = TrustRegistry()
    reg.enrol("a", pub, Role("edge", frozenset({"STORAGE_DISCHARGE"}), ("bess",), 50.0, rate_per_min=10 ** 9))
    gate = CommandGate(reg, clock=lambda: 1000.0, window=10 ** 6); seq = [0]

    def auth():
        seq[0] += 1
        gate.authorise(sign_command(h, "a", "a", seq[0], {"kind": "STORAGE_DISCHARGE", "target": "bess-1", "value": 1.0, "reason": ""}, ts=1000.0))
    out["zero-trust command sign + verify"] = (auth, 300, 50.0)

    from gridos.l2_mesh.mesh import MeshNetwork
    net = MeshNetwork(seed=5)
    for i in range(14):
        net.add_node(f"e{i}")
    for i in range(14):
        net.connect(f"e{i}", f"e{(i + 1) % 14}")
    net.discover(); mt = [0.0]

    def mesh():
        mt[0] += 1.0
        net.publish(f"e{int(mt[0]) % 14}", "telemetry", {"key": "f", "value": 50.0}, mt[0])      # one signed ledger transaction gossiped per tick
        net.tick(mt[0])
    out["mesh: 1 signed tx published + gossip tick (14 nodes)"] = (mesh, 60, 500.0)

    tw = S.build_cross_border_twin()
    for ar in tw.areas.values():                                        # a twin whose generators produce nothing blacks out at t=0 and then costs nothing: give every area its dispatch first
        for g in ar.generators:
            g.p = g.p_set = g.p_max * g.avail
    tw.step(0.5)
    assert all(ar.energized for ar in tw.areas.values()), "profile twin collapsed: the probe would measure a dead model"
    out["multi-area twin step (5 areas, cross-border)"] = ((lambda: tw.step(0.5)), 400, 500.0)

    from gridos.sim.demo_data import cosim
    def cs():
        return cosim()
    t0 = time.perf_counter(); d = cs(); wall = time.perf_counter() - t0
    out["__cosim"] = {"steps": d["steps"], "wall_s": wall}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--budget-ms", type=float, default=500.0); ap.add_argument("--fail-over", type=float, default=0.5)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "tick_profile.json")); ap.add_argument("--quick", action="store_true", help="fewer repetitions")
    a = ap.parse_args(argv)
    res: dict = {}; rows = []
    for name, spec in probes().items():
        if name == "__cosim":
            per = spec["wall_s"] * 1000 / spec["steps"]
            res["co-simulation exchange, per 0.5 s step (30 % loss + dup + reorder)"] = {"n": spec["steps"], "p50_ms": per, "p95_ms": per, "max_ms": per, "mean_ms": per, "budget_ms": 500.0}
            continue
        fn, n, budget = spec
        r = _time(fn, max(5, n // 5) if a.quick else n); r["budget_ms"] = min(budget, a.budget_ms) if budget >= 500 else budget; res[name] = r
    worst = []
    print(f"{'probe':62s} {'p50 ms':>9s} {'p95 ms':>9s} {'max ms':>9s} {'p95 / budget':>13s}")
    for name, r in sorted(res.items(), key=lambda kv: -kv[1]["p95_ms"]):
        frac = r["p95_ms"] / r["budget_ms"]; r["p95_over_budget"] = frac
        print(f"{name:62s} {r['p50_ms']:9.3f} {r['p95_ms']:9.3f} {r['max_ms']:9.3f} {frac*100:12.1f}%")
        if frac > a.fail_over:
            worst.append(name)
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {p}; probes above {a.fail_over*100:.0f} % of their budget: {worst or 'none'}")
    return 1 if worst else 0


if __name__ == "__main__":
    sys.exit(main())
