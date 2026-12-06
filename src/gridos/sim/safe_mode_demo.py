"""Closed-loop robustness demo: a real swing-equation island with the safe-mode supervisor in the loop.

Timeline (seconds): 5 link to the control centre cut | 10 largest gas unit trips | 12-20 ALL THREE frequency sensors return NaN | 24 one sensor sticks high, two others honest |
30-33 three forged commands refused by the zero-trust gate | 36 voltage collapses to 0.45 pu for 3 s | the rest: everything healthy again.
What it shows: the island survives on local protection (UFLS and synthetic inertia stay armed), remote orders and discretionary control are refused while data cannot be trusted,
the supervisor steps down one level at a time after a clean stretch. What it does not show: a guarantee. See l4_ai/safe_mode.py for the stated limits.
"""
from __future__ import annotations

import numpy as np

from gridos.l2_mesh.hsm import SoftHsm
from gridos.l2_mesh.zerotrust import CommandGate, Role, TrustRegistry, sign_command
from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.l4_ai.safe_mode import Mode, SafeModeSupervisor, SensorGuard, SensorSpec, apply_to_agent
from . import scenarios as S


def run(duration_s: float = 60.0, dt: float = 0.05, seed: int = 3) -> dict:
    a = S.build_demo_area(); a.generators[2].online = False; a.generators[2].p = 0.0
    a.generators[3].avail, a.generators[4].avail = 0.60, 0.55
    agent = EdgeAgent(a, dispatch_timeout_s=20.0); S._settle(a, agent, dt, 3.0); a.t = 0.0
    sup = SafeModeSupervisor({"frequency": SensorGuard("frequency", SensorSpec(40.0, 70.0, 10.0, 2.0), min_valid=2, hold_s=2.0, ref_tol=0.25)}, link_timeout_s=1.0, recover_n=40)
    sup.remember_setpoints({g.name: g.p_set for g in a.generators if g.synchronous})
    h = SoftHsm("demo"); h.login("demo"); pub = h.generate("edge")
    reg = TrustRegistry(); reg.enrol("edge", pub, Role("edge", frozenset({"STORAGE_DISCHARGE"}), ("bess",), 50.0, rate_per_min=1000))
    gate = CommandGate(reg, clock=lambda: 1000.0)
    rng = np.random.default_rng(seed)
    T, F, M, V = [], [], [], []
    events: list = []; seq = 0; tripped = False; forged_sent = forged_accepted = 0
    for _ in range(int(duration_s / dt)):
        t = a.t
        if t >= 10 and not tripped:
            a.trip_generator("gas-1"); tripped = True; events.append((round(t, 2), "EVENT", "gas-1 trips"))
        true_f = a.f
        if 12 <= t < 20:
            readings = {k: float("nan") for k in "abc"}
        elif 24 <= t < 26:
            readings = {"a": true_f + 0.003, "b": true_f - 0.002, "c": true_f + 0.55}               # one sticks high (slow drift so the rate test does not catch it, the vote does)
        else:
            readings = {k: true_f + rng.normal(0, 0.002) for k in "abc"}
        v_pu = 0.45 if 36 <= t < 39 else 1.0
        if 30 <= t < 33 and int(t / dt) % 20 == 0:
            seq += 1; env = sign_command(h, "edge", "edge", seq, {"kind": "STORAGE_DISCHARGE", "target": "bess-1", "value": 10.0, "reason": ""}, ts=1000.0)
            env["cmd"]["value"] = 49.0; forged_sent += 1
            if gate.authorise(env):
                forged_accepted += 1
            else:
                sup.report_spoof(t, "forged_command")
        d = sup.step(t, {"frequency": readings}, link_up=not (5 <= t < 22), voltage_pu=v_pu, references={"frequency": true_f})
        apply_to_agent(agent, d)
        if d.mode == Mode.NORMAL and 22 <= t:
            agent.comms_up = True                                                                    # link is back and trusted again
        agent.step(dt); a.step(dt)
        T.append(t); F.append(a.f); M.append(int(d.mode)); V.append(v_pu)
        for e in d.events:
            events.append((round(e[0], 2), e[1], e[2]))
    F = np.array(F); M = np.array(M)
    return {"t": np.array(T), "f": F, "mode": M, "voltage": np.array(V), "events": events, "nadir_hz": float(F.min()), "blackout": not a.energized or float(F.min()) < 47.5,
            "ufls_events": len(agent.ufls_log), "forged_sent": forged_sent, "forged_accepted": forged_accepted,
            "gate_log_intact": gate.verify_log(), "time_in_mode_s": {m.name: round(float((M == int(m)).sum() * dt), 1) for m in Mode}, "final_mode": Mode(int(M[-1])).name}


def summary() -> dict:
    r = run()
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("nadir_hz", "blackout", "ufls_events", "forged_sent", "forged_accepted", "gate_log_intact", "time_in_mode_s", "final_mode")} | {"transitions": r["events"]}
