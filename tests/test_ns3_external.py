import json
import subprocess
import sys
import time
import pytest
from gridos.cosim.federate import CoSimMaster, ExternalControlFederate, PowerFederate, run_external
from gridos.cosim.link import ReliableChannel, UdpEndpoint, UdpImpairProxy

ns3 = pytest.importorskip("ns", reason="pip install ns3")


def test_reliable_channel_over_real_ns3_link_under_loss():
    from gridos.cosim.ns3_link import Ns3Link, reset_world
    reset_world()
    ch = ReliableChannel(Ns3Link(delay_ms=25, loss=0.3, run=3), Ns3Link(delay_ms=25, loss=0.3, run=4))
    res, t = [], 0.0
    for k in range(25):
        res.append(ch.send(k, f"s{k}".encode(), t)); t += 0.5
    assert ch.stats["exactly_once_in_order"] and ch.stats["delivered"] == 25 and not ch.stats["gaps"]
    assert min(r.t_delivered - 0.5 * i for i, r in enumerate(res)) >= 0.025 - 1e-9        # ns-3 propagation delay is real
    assert ch.stats["retransmissions"] > 0


def test_centralised_automation_over_ns3_reacts_in_time_up_to_10pct_loss_and_edge_guard_never_depends_on_it():
    from gridos.sim.cascade_demo import run_cascade
    react, trips = {}, {}
    for tag, loss in (("0", 0.0), ("10", 0.1), ("30", 0.3), ("down", 1.0)):
        r = run_cascade("central", comms={"engine": "ns3", "delay_ms": 25, "loss": loss})
        react[tag] = None if r["guard"].t_ready is None else r["guard"].t_ready - r["guard"].t_detect
        trips[tag] = len(r["trips"])
    assert trips["0"] == 0 and trips["10"] == 0 and react["0"] > 0.1          # 25 ms each way + wait for the 0.5 s exchange boundary
    assert react["10"] >= react["0"] and react["30"] > react["10"]            # loss costs time (deterministic ns-3 streams)
    assert trips["30"] == (1 if react["30"] > 0.4 else 0)                     # breaker (0.5 s from overload, 0.1 s detection granularity) decides
    assert trips["down"] == 1 and react["down"] is None
    assert not run_cascade("edge")["trips"]


def test_external_simulator_process_over_udp_with_lossy_network_in_between():
    from gridos.sim.cascade_demo import build
    from gridos.l1_twin.powerflow import BR_STATUS
    sim, ug, _, agents, _ = build(guard="none")
    row = ug.line_rows["L1-6"]
    sim.schedule(1.8, lambda s: s.grid.live.branch.__setitem__((row, BR_STATUS), 0))
    master_ep = UdpEndpoint(0, send_channel=0, recv_channel=1, rto_s=0.02)
    proxy = UdpImpairProxy(("127.0.0.1", master_ep.port), ("127.0.0.1", 1), loss=0.25, dup=0.1, delay=0.003, seed=5)
    proxy.start()
    master_ep.peer = ("127.0.0.1", proxy.port)
    p = subprocess.Popen([sys.executable, "tools/external_comm_sim_example.py", str(proxy.port), "40"], stdout=subprocess.PIPE, text=True)
    try:
        port = int(p.stdout.readline().split()[-1])
        proxy.b = ("127.0.0.1", port)
        applied = []
        m = CoSimMaster(None, None, 0.5, 0.45)
        ext = ExternalControlFederate(master_ep, timeout_s=1.0)
        st = run_external(m, PowerFederate(sim, agents), ext, 4.0, lambda s, cmd: applied.append(cmd))
        assert st.steps == 8 and st.up_delivered == 8 and st.up_lost == 0                  # every step answered despite 25 % loss
        assert applied and applied[0]["shed"] is True                                       # overload seen by the external simulator
        assert master_ep.rx.exactly_once_in_order and proxy.dropped > 0
    finally:
        p.kill(); proxy.stop(); master_ep.close()
