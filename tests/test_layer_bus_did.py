import pytest

from gridos.interlayer.bus import MATRIX, Bus, BusError, fault_bypass_latency
from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.did_zkp import (DidRegistry, G, P, Q, SchnorrProof, issue_credential, keygen, prove, prove_one_of, valid_public, verify_credential,
                                    verify_one_of, verify_proof)


def test_matrix_edges_are_enforced_both_ways():
    b = Bus()
    assert b.publish("L1", "L4", "fault", 1) and b.publish("L4", "L1", "trip", 1) and b.publish("L3", "L4", "paths", 1)
    for e in (("L1", "L3"), ("L5", "L3"), ("L2", "L4"), ("L5", "L1"), ("L3", "L2")):
        with pytest.raises(BusError):
            b.publish(*e, "x", 1)
    with pytest.raises(BusError):
        b.read("L2", "L3")
    assert len(b.rejected) >= 5


def test_non_strict_mode_logs_extra_edges():
    b = Bus(strict=False)
    assert b.publish("L5", "L3", "forecast", 1) and ("L5", "L3") in b.extra_edges


def test_mailbox_is_bounded_and_latest_wins():
    b = Bus(depth=4)
    for i in range(10):
        b.publish("L1", "L2", "m", i)
    assert b.dropped == 6
    assert b.read("L2", "L1")[0].payload == 9
    assert b.read("L2", "L1") == []


def test_fault_reaches_the_breaker_while_other_layers_are_stalled():
    r = fault_bypass_latency({"L2", "L3", "L5"})
    assert r["tripped"] and r["latency_ms"] < 50 and r["layer_steps"]["L2"] == 0 and r["layer_steps"]["L4"] > 50 and not r["errors"]


def test_a_failing_layer_does_not_stop_the_others():
    bus = Bus(); n = {"ok": 0}
    def bad(b): raise RuntimeError("boom")
    def good(b): n["ok"] += 1
    r = bus.run_layers({"L2": bad, "L4": good}, {"L2": 0.002, "L4": 0.002}, 0.1)
    assert n["ok"] > 10 and r["errors"] and r["errors"][0][0] == "L2"


# ---------------------------------------------------------------- DID / ZKP
def test_group_parameters_are_consistent():
    assert pow(G, Q, P) == 1 and valid_public(pow(G, 12345, P)) and not valid_public(P - 1) and not valid_public(1)


def test_schnorr_completeness_soundness_and_context_binding():
    x, y = keygen(); ctx = b"verifier|nonce"
    p = prove(x, y, ctx)
    assert verify_proof(y, p, ctx)
    assert not verify_proof(y, p, b"other verifier|nonce")                       # replay to another verifier
    assert not verify_proof(y, prove(x + 1, y, ctx), ctx)                        # wrong secret
    assert not verify_proof(y, SchnorrProof(p.t, (p.s + 1) % Q), ctx)
    x2, y2 = keygen()
    assert not verify_proof(y2, p, ctx)
    assert not verify_proof(1, p, ctx)


def test_or_proof_hides_which_key_and_rejects_outsiders():
    keys = [keygen() for _ in range(5)]; ys = [k[1] for k in keys]; ctx = b"c"
    for i in (0, 2, 4):
        assert verify_one_of(ys, prove_one_of(keys[i][0], i, ys, ctx), ctx)
    op = prove_one_of(keys[1][0], 1, ys, ctx)
    assert not verify_one_of(ys, op, b"other") and not verify_one_of(ys[:-1], op, ctx)
    op.ss[3] = (op.ss[3] + 1) % Q
    assert not verify_one_of(ys, op, ctx)
    xo, yo = keygen()
    with pytest.raises(AssertionError):
        prove_one_of(xo, 0, ys, ctx)                                             # not a member: cannot even build a proof


def test_or_proof_branches_are_indistinguishable_in_form():
    keys = [keygen() for _ in range(4)]; ys = [k[1] for k in keys]
    op = prove_one_of(keys[2][0], 2, ys, b"c")
    for i in range(4):                                                           # every branch satisfies the same verification equation
        assert pow(G, op.ss[i], P) == (op.ts[i] * pow(ys[i], op.cs[i], P)) % P


def test_did_credentials_signature_validity_revocation_and_claims():
    reg = DidRegistry(); ca, dev, rogue = Identity("ca"), Identity("dev"), Identity("rogue")
    reg.register(ca); d = reg.register(dev)
    assert d.did.startswith("did:gridos:") and reg.resolve(d.did).public_ed25519 == dev.public
    cred = issue_credential(ca, d.did, {"role": "meter"}, 0.0, 100.0, "c1")
    assert verify_credential(cred, reg, 50.0, {"role": "meter"}) == (True, "ok")
    assert verify_credential(cred, reg, 150.0)[1] == "outside validity"
    assert verify_credential(cred, reg, 50.0, {"role": "relay"})[1] == "claim role mismatch"
    forged = {**cred, "claims": {"role": "admin"}}
    assert verify_credential(forged, reg, 50.0)[1] == "bad signature"
    assert verify_credential(issue_credential(rogue, d.did, {}, 0, 100, "c2"), reg, 50.0)[1] == "unknown issuer"
    reg.revoked.add("c1")
    assert verify_credential(cred, reg, 50.0)[1] == "revoked"
    assert verify_credential({"x": 1}, reg, 0.0)[1] == "malformed"
