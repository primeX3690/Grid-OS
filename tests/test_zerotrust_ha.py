import pytest

from gridos.ha.edge_node import Cluster, FencedActuator, LeaseStore, SubstationNode, UplinkBuffer
from gridos.l2_mesh.hsm import HsmError, SoftHsm, verify
from gridos.l2_mesh.zerotrust import CommandGate, GatedSink, Role, TrustRegistry, sign_command
from gridos.l4_ai.kinetic import Command, RecordingSink


def _setup(now=1000.0):
    h = SoftHsm("pin1"); h.login("pin1"); pa = h.generate("a"); pb = h.generate("b"); pc = h.generate("c")
    reg = TrustRegistry()
    reg.enrol("a", pa, Role("edge", frozenset({"STORAGE_DISCHARGE", "OPEN_BREAKER"}), ("feeder", "bess"), 50.0, rate_per_min=3))
    reg.enrol("b", pb, Role("ops", frozenset({"OPEN_BREAKER"}), ("feeder",), 50.0))
    reg.enrol("c", pc, Role("viewer", frozenset(), ("",), 0.0))
    clock = [now]
    return h, reg, CommandGate(reg, clock=lambda: clock[0]), clock


def _env(h, who, seq, kind="STORAGE_DISCHARGE", target="bess-1", value=1.0, ts=1000.0):
    return sign_command(h, who, who, seq, {"kind": kind, "target": target, "value": value, "reason": ""}, ts=ts)


def test_hsm_keys_are_not_exportable_and_pin_locks():
    h = SoftHsm("1234", max_failures=3)
    with pytest.raises(HsmError):
        h.generate("k")                              # not logged in
    for _ in range(3):
        with pytest.raises(HsmError):
            h.login("bad")
    with pytest.raises(HsmError, match="locked"):
        h.login("1234")
    h2 = SoftHsm("1234"); h2.login("1234"); pub = h2.generate("k")
    with pytest.raises(HsmError):
        h2.export("k")
    sig = h2.sign("k", b"x")
    assert verify(pub, b"x", sig) and not verify(pub, b"y", sig)
    assert h2.verify_audit()
    h2.audit[1]["ev"] = "tampered"
    assert not h2.verify_audit()


def test_gate_allows_valid_and_denies_forged_stale_replayed_overlimit_wrongrole():
    h, reg, g, clock = _setup()
    assert g.authorise(_env(h, "a", 1))
    assert not g.authorise(_env(h, "a", 1))                              # replay
    e = _env(h, "a", 2); e["cmd"]["value"] = 2.0
    assert not g.authorise(e)                                            # forged after signing
    assert not g.authorise(_env(h, "a", 3, ts=900.0))                    # stale
    assert not g.authorise(_env(h, "a", 4, value=500.0))                 # above role limit
    assert not g.authorise(_env(h, "c", 1))                              # viewer role
    assert not g.authorise(_env(h, "a", 5, target="other-1"))            # outside scope
    assert not g.authorise({"cmd": 1})                                   # malformed
    assert g.verify_log()
    g.log[0]["why"] = "x"
    assert not g.verify_log()


def test_two_person_rule_and_revocation_and_rate_limit():
    h, reg, g, clock = _setup()
    brk = _env(h, "a", 1, "OPEN_BREAKER", "feeder-1")
    assert not g.authorise(brk)                                          # no second signature
    same = brk
    assert not g.authorise(brk, same)                                    # same issuer cannot co-sign
    co = _env(h, "b", 1, "OPEN_BREAKER", "feeder-1")
    assert g.authorise(brk, co)
    for s in (10, 11, 12):
        assert g.authorise(_env(h, "a", s)) or s == 12
    assert not g.authorise(_env(h, "a", 13))                             # rate limit (3/min, already used: 1 breaker + 2..)
    reg.revoke("a")
    assert not g.authorise(_env(h, "a", 20))


def test_gated_sink_blocks_unauthorised_node():
    h, reg, g, clock = _setup()
    sink = RecordingSink(); n = [0]
    def cosign(c, ts):
        n[0] += 1; return sign_command(h, "b", "b", n[0], c, ts)
    gs = GatedSink(sink, g, h, "a", "a", cosign, operation_mode="CLOSED_LOOP")
    gs.send(Command("STORAGE_DISCHARGE", "bess-1", 5.0)); gs.send(Command("OPEN_BREAKER", "feeder-1"))
    gs.send(Command("STORAGE_DISCHARGE", "bess-1", 900.0))              # above role limit
    assert [c.kind for c in sink.sent] == ["STORAGE_DISCHARGE", "OPEN_BREAKER"] and gs.blocked == 1


# ---------------------------------------------------------------- HA
def test_single_leader_then_failover_within_lease():
    c = Cluster(["a", "b", "c"], LeaseStore(3, 3.0)); t = 0.0
    while t < 10:
        c.tick(t); t += 0.25
    assert len(c.leaders(10.0)) == 1
    lead = c.leaders(10.0)[0]; c.replicas[lead].alive = False
    first = None; t = 10.0
    while t < 20:
        c.tick(t)
        if first is None and c.leaders(t):
            first = t
        assert len(c.leaders(t)) <= 1
        t += 0.25
    assert first is not None and first - 10.0 <= 3.0 + 1.0
    assert c.store.token >= 2


def test_minority_partition_cannot_take_the_lease():
    s = LeaseStore(3, 3.0)
    assert s.acquire("a", 0.0) == 1
    s.partition("b", [0, 1])                                             # b reaches only voter 2
    assert s.acquire("b", 10.0) is None


def test_fencing_blocks_a_stale_leader_with_a_slow_clock():
    c = Cluster(["a", "b", "c"], LeaseStore(3, 3.0)); t = 0.0
    while t < 10:
        c.tick(t); t += 0.25
    old = c.leaders(10.0)[0]; c.store.partition(old); c.replicas[old].clock_lag_s = 2.5
    for k in range(60):
        t = 10.0 + k * 0.25; c.tick(t); c.act(t, "open")
    assert any(w == old for _, w, _, _ in c.actuator.rejected)
    toks = [tok for _, _, tok, _ in c.actuator.applied]
    assert toks == sorted(toks)                                          # applied tokens never go backwards


def test_fenced_actuator_is_monotonic():
    a = FencedActuator()
    assert a.apply(0, "x", 2, "o") and not a.apply(1, "y", 1, "o") and a.apply(2, "x", 2, "o") and a.apply(3, "z", 3, "o")


def test_edge_commands_require_current_quorum_lease_even_if_local_lease_looks_valid():
    c = Cluster(["a", "b", "c"], LeaseStore(3, 3.0))
    for t in (0.0, 0.25, 0.5):
        c.tick(t)
    leader = c.leaders(0.5)[0]
    c.store.partition(leader)
    c.replicas[leader].clock_lag_s = 2.5
    results = c.act(4.0, "sample-command")
    assert results == [(leader, False)]
    assert c.actuator.rejected[-1][1] == leader
    assert not c.actuator.applied


def test_uplink_buffer_never_drops_alarms_before_telemetry():
    b = UplinkBuffer(capacity=5)
    b.put("alarm", "A", 0)
    for i in range(20):
        b.put("telemetry", i, i)
    assert any(m.kind == "alarm" for m in b.q) and b.dropped_telemetry > 0 and b.dropped_alarms == 0
    out = []; b.drain(lambda m: out.append(m) or True)
    assert [m.seq for m in out] == sorted(m.seq for m in out)


def test_node_keeps_controlling_without_uplink_and_delivers_alarms_after():
    n = SubstationNode("s", lambda m: "shed" if m < 49.0 else None); t = 0.0
    for i in range(100):
        t += 1.0
        if i == 20:
            n.uplink_up = False
        if i == 80:
            n.uplink_up = True
        n.step(t, 48.0 if 30 <= i < 33 else 50.0)
    assert n.local_actions == 3 and sum(m.kind == "alarm" for m in n.received) == 3 and n.autonomous_s >= 59.0
