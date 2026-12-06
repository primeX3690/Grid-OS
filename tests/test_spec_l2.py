"""Design-note part 2, Layer 2: AES-256 + KEM channel, frequency-hopping fallback, border validation nodes."""
import networkx as nx

from gridos.l2_mesh.border import BorderError, BorderGate, BoundaryNode
from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.fhss import (FollowerJammer, HopSequence, NarrowbandJammer, PulsedBroadbandJammer, RadioProfile, SweepJammer,
                                 radio_fallback, radio_loss, simulate_link)
from gridos.l2_mesh.mesh import MeshNetwork
from gridos.l2_mesh.pqc import CIPHERS, SecureChannel, default_kem


# ----------------------------------------------------------------------------- AES-256 + Kyber channel
def test_aes256gcm_channel_roundtrip_tamper_and_domain_separation():
    kem = default_kem()
    pk, sk = kem.keygen()
    ct, ss = kem.encaps(pk)
    ss2 = kem.decaps(sk, ct)
    assert "aes256gcm" in CIPHERS
    a, b = SecureChannel(ss, "aes256gcm"), SecureChannel(ss2, "aes256gcm")
    blob = a.seal(b"breaker 12 open", b"aad")
    assert b.open(blob, b"aad") == b"breaker 12 open"
    for bad in (blob[:-1] + bytes([blob[-1] ^ 1]), ):
        try:
            b.open(bad, b"aad"); assert False
        except Exception:
            pass
    try:
        b.open(blob, b"other-aad"); assert False
    except Exception:
        pass
    try:
        SecureChannel(ss2, "chacha20poly1305").open(blob, b"aad"); assert False          # keys are cipher-separated
    except Exception:
        pass
    try:
        SecureChannel(ss, "rot13"); assert False
    except ValueError:
        pass


def test_default_channel_unchanged():
    kem = default_kem(); pk, sk = kem.keygen(); ct, ss = kem.encaps(pk)
    assert SecureChannel(ss).cipher == "chacha20poly1305"


# ----------------------------------------------------------------------------- frequency hopping
def test_hop_sequence_is_keyed_deterministic_and_uniform():
    a, b, c = HopSequence(b"k" * 32, 64), HopSequence(b"k" * 32, 64), HopSequence(b"x" * 32, 64)
    sa = [a.channel(i) for i in range(2000)]
    assert sa == [b.channel(i) for i in range(2000)] and sa != [c.channel(i) for i in range(2000)]
    counts = [sa.count(ch) for ch in range(64)]
    assert min(counts) > 10 and max(counts) < 60


def test_hopping_beats_fixed_channel_against_narrowband_jamming():
    nb = NarrowbandJammer(frozenset(range(8)))                    # 8 of 64 channels, incl. the fixed one
    assert simulate_link(jammer=nb, hop=False).ratio == 0.0
    hop = simulate_link(jammer=nb, hop=True).ratio
    assert 0.8 < hop < 0.95                                       # ~ 1 - 8/64
    assert simulate_link(jammer=nb, hop=True, repeat=2).ratio > 0.97


def test_repetition_coding_against_pulsed_broadband():
    pb = PulsedBroadbandJammer(0.3, 64)
    r1, r2, r3 = (simulate_link(jammer=pb, repeat=k).ratio for k in (1, 2, 3))
    assert 0.65 < r1 < 0.75 and r2 > r1 + 0.1 and r3 > r2


def test_short_dwell_defeats_a_follower_jammer():
    long_dwell = simulate_link(jammer=FollowerJammer(0.003, 0.01), dwell_s=0.01).ratio
    short_dwell = simulate_link(jammer=FollowerJammer(0.003, 0.002), dwell_s=0.002).ratio
    assert long_dwell < 0.4 and short_dwell > 0.99


def test_clock_error_beyond_the_dwell_guard_breaks_the_link():
    assert simulate_link(clock_error_s=0.0).ratio > 0.99
    assert simulate_link(clock_error_s=0.006).ratio == 0.0         # 1 ms packet + 2 x 6 ms > 10 ms dwell


def _line_mesh(n=6):
    m = MeshNetwork(seed=5)
    names = [f"n{i}" for i in range(n)]
    for x in names:
        m.add_node(x)
    for a, b in zip(names, names[1:]):
        m.connect(a, b, 0.01)
    m.discover()
    return m, names, {x: (10.0 * i, 0.0) for i, x in enumerate(names)}


def test_fibre_cut_partitions_the_mesh_and_radio_fallback_heals_it():
    m, names, pos = _line_mesh()
    rep = radio_fallback(m, [("n2", "n3")], pos, RadioProfile(range_km=25.0, jammer=NarrowbandJammer(frozenset(range(6)))))
    assert rep["connected"] and rep["radio_edges"] and 0.0 < rep["radio_loss"] < 0.5
    tx = m.publish("n0", "telemetry", {"key": "f", "value": 50.0}, 1.0)
    for r in range(15):
        m.tick(1.0 + r * 0.01)
    m.anti_entropy()
    assert tx.tx_id in m.nodes["n5"].ledger.txs                    # the record crossed the cut over the radio edges


def test_without_radio_range_the_mesh_stays_partitioned():
    m, names, pos = _line_mesh()
    rep = radio_fallback(m, [("n2", "n3")], pos, RadioProfile(range_km=5.0))
    assert not rep["connected"] and rep["components"] == 2


def test_radio_loss_grows_with_jamming_and_shrinks_with_repetition():
    clean = radio_loss(RadioProfile())
    jam = radio_loss(RadioProfile(jammer=PulsedBroadbandJammer(0.4, 64), repeat=1))
    jam3 = radio_loss(RadioProfile(jammer=PulsedBroadbandJammer(0.4, 64), repeat=3))
    assert clean < jam3 < jam


# ----------------------------------------------------------------------------- border validation nodes
def _gate(**kw):
    a, b = BoundaryNode("IN", Identity("IN-border")), BoundaryNode("NP", Identity("NP-border"))
    a.pin(b); b.pin(a)
    return BorderGate(a, b, **kw)


def test_handshake_needs_pinned_keys_and_builds_an_aes256_channel():
    g = _gate()
    s = g.handshake(0.0)
    assert s.channel.cipher == "aes256gcm"
    a, b = BoundaryNode("IN", Identity("x")), BoundaryNode("NP", Identity("y"))        # nobody pinned anybody
    try:
        BorderGate(a, b).handshake(0.0); assert False
    except BorderError:
        pass
    a.pin(b)                                                                           # only one side pinned: still refused
    try:
        BorderGate(a, b).handshake(0.0); assert False
    except BorderError:
        pass


def test_accepted_window_is_one_dual_signed_ledger_record():
    g = _gate()
    g.handshake(0.0)
    r = g.settle_window(1, 1000.0, 980.0, now=10.0)                # 2 % corridor loss agreed
    assert r.accepted and r.tx_id in g.ledger.txs
    payload = g.ledger.txs[r.tx_id].payload
    assert g.verify_record(payload)
    forged = {**payload, "b_mwh": 990.0}                           # a country quietly edits its own reading
    assert not g.verify_record(forged)
    assert g.authorize(300.0, 10.0) == (True, "ok")


def test_meter_disagreement_closes_the_gate_until_reconciled():
    g = _gate()
    g.handshake(0.0)
    r = g.settle_window(2, 1000.0, 900.0, now=20.0)
    assert not r.accepted and "disagreement" in r.reason
    assert g.ledger.txs[r.tx_id].kind == "border_dispute"
    ok, why = g.authorize(100.0, 20.0)
    assert not ok and "closed" in why
    r2 = g.reconcile(2, 1000.0, 980.0, now=30.0)
    assert r2.accepted and g.authorize(100.0, 30.0)[0]


def test_authorize_enforces_limit_and_session_freshness():
    g = _gate(limit_mw=400.0, session_ttl_s=100.0)
    g.handshake(0.0)
    assert not g.authorize(500.0, 10.0)[0]
    assert g.authorize(400.0, 10.0)[0]
    assert not g.authorize(100.0, 500.0)[0]                        # session expired
    try:
        g.settle_window(1, 1.0, 0.98, now=500.0); assert False
    except BorderError:
        pass
