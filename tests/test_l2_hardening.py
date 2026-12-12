import random
import time

import pytest
from hypothesis import given, settings, strategies as st

from gridos.l2_mesh.batch import merkle_levels, proof_for, root_from, seal_batch
from gridos.l2_mesh.crypto import Identity, canonical
from gridos.l2_mesh.dag import DagLedger, LedgerError, Tx
from gridos.l2_mesh.mesh import MeshNetwork
from gridos.l2_mesh.pki import CertAuthority, PkiError, TrustStore
from gridos.l2_mesh.replay import ReplayWindow


# ---------------------------------------------------------------------------------------------------- replay window
def test_replay_window_accepts_out_of_order_once_and_rejects_replays_and_stale():
    w = ReplayWindow(8)
    for s in (1, 2, 5):
        assert w.check(s) == "ok"; w.accept(s)
    assert w.check(4) == "ok"; w.accept(4)                   # late but inside the window
    assert w.check(4) == "replay" and w.check(5) == "replay"
    w.accept(20)
    assert w.check(12) == "stale" and w.check(13) == "ok" and w.check(0) == "invalid"


@given(st.lists(st.integers(min_value=1, max_value=300), min_size=1, max_size=200))
@settings(max_examples=150, deadline=None)
def test_property_replay_window_never_accepts_a_number_twice(seqs):
    w, accepted = ReplayWindow(64), []
    for s in seqs:
        if w.check(s) == "ok":
            w.accept(s); accepted.append(s)
    assert len(accepted) == len(set(accepted))


def _chain(ident, n, ledger, start_seq=1, rng=None, t0=0.0):
    rng = rng or random.Random(1)
    out = []
    for i in range(n):
        tx = Tx.create(ident, ledger.select_parents(rng), "telemetry", {"i": i}, t0 + i, seq=start_seq + i)
        ledger.add(tx); out.append(tx)
    return out


def test_ledger_rejects_replays_stale_and_equivocation():
    a = Identity("a"); led = DagLedger(replay_window=16)
    led.register(a)
    txs = _chain(a, 5, led)
    with pytest.raises(LedgerError, match="duplicate"):
        led.add(txs[2])
    fork = Tx.create(a, [DagLedger.GENESIS], "telemetry", {"evil": 1}, 99.0, seq=3)       # same issuer + seq, different content
    with pytest.raises(LedgerError, match="equivocation"):
        led.add(fork)
    assert led.evidence and led.evidence[0]["seq"] == 3 and txs[2].tx_id in led.evidence[0]["tx_ids"]
    far = Tx.create(a, led.tips(), "telemetry", {"x": 1}, 50.0, seq=200); led.add(far)
    old = Tx.create(a, [DagLedger.GENESIS], "telemetry", {"late": 1}, 6.0, seq=6)
    with pytest.raises(LedgerError, match="stale"):
        led.add(old)
    led.add(old, live=False)                                                              # bulk sync / anti-entropy skips the window


def test_pruned_transactions_cannot_be_replayed_into_the_ledger():
    a = Identity("a"); led = DagLedger(replay_window=64)
    led.register(a)
    txs = _chain(a, 60, led)
    assert led.prune(cut_ts=50.0)["pruned"] > 20
    victim = next(t for t in txs if t.tx_id not in led.txs and t.tx_id not in led.stubs)
    with pytest.raises(LedgerError, match="replay"):
        led.add(victim)


def test_timestamp_skew_bound():
    a = Identity("a"); led = DagLedger(max_skew_s=5.0); led.register(a)
    with pytest.raises(LedgerError, match="skew"):
        led.add(Tx.create(a, [DagLedger.GENESIS], "telemetry", {}, 1000.0), now=0.0)
    assert led.add(Tx.create(a, [DagLedger.GENESIS], "telemetry", {}, 3.0), now=0.0)


def test_mesh_detects_a_double_signing_node_through_equivocation_evidence():
    net = MeshNetwork(seed=3, use_seq=True, ledger_kwargs={"replay_window": 256})
    for n in "abcd":
        net.add_node(n)
    for x, y in (("a", "b"), ("b", "c"), ("c", "d"), ("a", "c")):
        net.connect(x, y, loss=0.0)
    net.discover()
    t1 = net.publish("a", "telemetry", {"key": "k", "value": 1.0}, 1.0)
    net.tick(1.0); net.tick(1.1)
    nd = net.nodes["a"]
    t2 = Tx.create(nd.ident, [DagLedger.GENESIS], "telemetry", {"key": "k", "value": 9.0}, 1.2, seq=t1.seq)   # same seq, other value
    net._broadcast("a", t2)
    for i in range(4):
        net.tick(2.0 + i)
    assert net.reject_reasons.get("equivocation", 0) >= 1
    assert any("a" in n.ledger.quarantined for n in net.nodes.values())


# ---------------------------------------------------------------------------------------------------- pruning / snapshot
def _busy_ledger(n=3000, issuers=3, seed=2):
    ids = [Identity(f"n{i}") for i in range(issuers)]
    led = DagLedger(replay_window=512)
    for i in ids:
        led.register(i)
    rng, sizes = random.Random(seed), []
    seq = {i.name: 0 for i in ids}
    for k in range(n):
        ident = ids[k % issuers]
        seq[ident.name] += 1
        led.add(Tx.create(ident, led.select_parents(rng), "telemetry", {"k": k}, float(k), seq=seq[ident.name]))
        if k % 500 == 499:
            led.prune(cut_ts=k - 300.0)
        sizes.append(len(led.txs))
    return led, ids, sizes


def test_pruning_bounds_memory_and_keeps_the_dag_valid():
    led, ids, sizes = _busy_ledger()
    assert max(sizes[500:]) < 1000 and len(led.txs) < 900 and led.pruned_count > 1500        # 3000 txs, bounded live set
    assert led.acyclic() and led.epoch >= 5
    assert not [t for t in led.tips() if t not in led.txs and t not in led.stubs and t != DagLedger.GENESIS]


def test_pruning_does_not_change_the_weight_of_surviving_transactions():
    ids = [Identity(f"n{i}") for i in range(3)]
    led = DagLedger(); [led.register(i) for i in ids]
    rng = random.Random(4)
    for k in range(400):
        led.add(Tx.create(ids[k % 3], led.select_parents(rng), "telemetry", {"k": k}, float(k)))
    before = {t: led.cumulative_weight(t) for t in led.txs}
    res = led.prune(cut_ts=250.0)
    assert res["pruned"] > 50
    assert all(led.cumulative_weight(t) == w for t, w in before.items() if t in led.txs)


def test_late_transaction_may_reference_the_frontier_but_not_a_pruned_interior_id():
    led, ids, _ = _busy_ledger(n=1200)
    stub = next(iter(led.stubs))
    ok = Tx.create(ids[0], [stub], "telemetry", {"late": 1}, 5000.0, seq=10_000)
    assert led.add(ok) is True
    gone = "deadbeef" * 8
    bad = Tx.create(ids[1], [gone], "telemetry", {"late": 2}, 5001.0, seq=10_001)
    assert led.add(bad) is False and bad.tx_id not in led.txs                          # parked as orphan, never attached
    assert led._orphan_n >= 1


def test_orphan_pool_is_bounded():
    a = Identity("a"); led = DagLedger(orphan_cap=10); led.register(a)
    for i in range(50):
        led.add(Tx.create(a, [f"missing{i}"], "telemetry", {"i": i}, float(i)))
    assert led._orphan_n <= 10


def test_new_node_bootstraps_from_a_quorum_signed_snapshot_and_converges():
    led, ids, _ = _busy_ledger(n=1500)
    committee = [Identity("cp1"), Identity("cp2"), Identity("cp3")]
    snap = led.make_snapshot(committee)
    pubs = {c.name: c.public for c in committee}
    fresh = DagLedger.from_snapshot(snap, pubs, quorum=2, replay_window=512)
    for tx in sorted(led.txs.values(), key=lambda t: t.ts):
        fresh.add(tx, live=False)
    assert set(fresh.tips()) == set(led.tips()) and set(fresh.txs) == set(led.txs) and fresh.pruned_root == led.pruned_root
    nxt = Tx.create(ids[0], led.tips(), "telemetry", {"after": 1}, 9000.0, seq=50_000)
    assert led.add(nxt) and fresh.add(nxt) and set(fresh.tips()) == set(led.tips())


def test_forged_or_under_signed_snapshots_are_refused():
    led, ids, _ = _busy_ledger(n=800)
    committee = [Identity("cp1"), Identity("cp2"), Identity("cp3")]
    pubs = {c.name: c.public for c in committee}
    snap = led.make_snapshot(committee)
    snap.frontier = snap.frontier[:-1] + [("f" * 64, 1.0)]                               # tampered after signing
    with pytest.raises(LedgerError, match="valid committee signatures"):
        DagLedger.from_snapshot(snap, pubs, quorum=2)
    one = led.make_snapshot(committee[:1])
    with pytest.raises(LedgerError):
        DagLedger.from_snapshot(one, pubs, quorum=2)
    outsiders = led.make_snapshot([Identity("evil1"), Identity("evil2")])
    with pytest.raises(LedgerError):
        DagLedger.from_snapshot(outsiders, pubs, quorum=2)


# ---------------------------------------------------------------------------------------------------- PKI
@pytest.fixture
def pki():
    root = CertAuthority("root")
    ica = CertAuthority("ica", parent=root, now=0.0)
    return root, ica, TrustStore({"root": root.ident.public})


def test_chain_to_a_trusted_root_verifies_and_every_failure_mode_is_refused(pki):
    root, ica, ts = pki
    n = Identity("n1")
    cert = ica.issue("n1", n.public, "node", now=0.0, valid_s=100.0)
    ts.verify(cert, [ica.cert], now=50.0)
    for bad_now, msg in ((200.0, "validity"), (-5.0, "validity")):
        with pytest.raises(PkiError, match=msg):
            ts.verify(cert, [ica.cert], now=bad_now)
    with pytest.raises(PkiError, match="no CA certificate"):
        ts.verify(cert, [], now=50.0)                                                    # missing intermediate
    rogue = CertAuthority("rogue")
    with pytest.raises(PkiError):
        ts.verify(rogue.issue("n1", n.public, "node"), [rogue.cert], now=1.0)             # self-made CA
    with pytest.raises(PkiError, match="not a node"):
        ts.verify(ica.cert, [ica.cert], now=1.0)
    forged = type(cert)(cert.subject, Identity("x").public, cert.role, cert.serial, cert.issuer, cert.not_before, cert.not_after, cert.sig)
    with pytest.raises(PkiError, match="bad signature"):
        ts.verify(forged, [ica.cert], now=1.0)                                            # key swapped after signing


def test_revocation_and_crl_replay(pki):
    root, ica, ts = pki
    c = ica.issue("n1", Identity("n1").public, "node", now=0.0, valid_s=1e6)
    ts.verify(c, [ica.cert], 1.0)
    crl = ica.revoke(c.serial)
    assert ts.apply_crl(crl, ica.cert)
    with pytest.raises(PkiError, match="revoked"):
        ts.verify(c, [ica.cert], 1.0)
    assert not ts.apply_crl(crl, ica.cert)                                                # replay of the same list
    forged = type(crl)(crl.issuer, 99, (), b"x" * 64)
    assert not ts.apply_crl(forged, ica.cert)                                             # un-signed 'empty' list cannot un-revoke
    other = CertAuthority("ica2", parent=root)
    with pytest.raises(PkiError, match="path too long"):
        sub = CertAuthority("sub", parent=other); sub2 = CertAuthority("sub2", parent=sub)
        ts.verify(sub2.issue("n9", Identity("n9").public, "node"), [sub2.cert, sub.cert, other.cert], now=1.0)


def _mesh(pki_store=None, ca_chain=None, ca=None):
    net = MeshNetwork(seed=5, trust_store=pki_store)
    for n in ("a", "b", "c", "rogue"):
        net.add_node(n)
    for x, y in (("a", "b"), ("b", "c"), ("c", "rogue"), ("a", "c")):
        net.connect(x, y, loss=0.0)
    if ca is not None:
        net.provision(ca, ca_chain, only=["a", "b", "c"])                                 # the rogue never gets a certificate
    return net


def test_tofu_accepts_an_uninvited_node_pki_does_not(pki):
    root, ica, ts = pki
    tofu = _mesh()
    tofu.discover()
    tx = tofu.publish("rogue", "telemetry", {"key": "k", "value": 1.0}, 1.0)
    for i in range(3):
        tofu.tick(1.0 + i)
    assert tx.tx_id in tofu.nodes["a"].ledger.txs                                          # v0.6: whoever joins is trusted
    net = _mesh(ts, [ica.cert], ica)
    net.discover(now=1.0)
    r = net.nodes["rogue"]
    tx = Tx.create(r.ident, net.nodes["a"].ledger.tips(), "telemetry", {"key": "k", "value": 1.0}, 1.0)     # a rogue bypasses its own ledger
    net._broadcast("rogue", tx)
    ok = net.publish("a", "telemetry", {"key": "k", "value": 2.0}, 1.0)
    for i in range(4):
        net.tick(1.0 + i)
    assert tx.tx_id not in net.nodes["a"].ledger.txs and net.reject_reasons.get("unknown issuer", 0) >= 1
    assert ok.tx_id in net.nodes["c"].ledger.txs


def test_revoking_a_node_drops_its_key_everywhere(pki):
    root, ica, ts = pki
    net = _mesh(ts, [ica.cert], ica)
    net.discover(now=1.0)
    assert all("b" in n.ledger.keys for n in net.nodes.values() if n.name != "rogue")
    net.revoke(ica, net.nodes["b"].cert.serial)
    tx = net.publish("b", "telemetry", {"key": "k", "value": 1.0}, 5.0)
    for i in range(4):
        net.tick(5.0 + i)
    assert all("b" not in n.ledger.keys for n in net.nodes.values())
    assert tx is None or tx.tx_id not in net.nodes["c"].ledger.txs


def test_key_rollover_keeps_old_signatures_valid_and_new_key_working():
    a, a2 = Identity("a"), Identity("a")
    led = DagLedger(); led.register(a)
    old = Tx.create(a, [DagLedger.GENESIS], "telemetry", {"v": 1}, 10.0)
    led.register_key("a", a2.public, not_before=100.0)
    new = Tx.create(a2, [DagLedger.GENESIS], "telemetry", {"v": 2}, 150.0)
    assert led.add(new) and led.add(old, live=False)
    stale = Tx.create(a, [DagLedger.GENESIS], "telemetry", {"v": 3}, 160.0)                # old key used after the rollover
    with pytest.raises(LedgerError, match="bad signature"):
        led.add(stale)


# ---------------------------------------------------------------------------------------------------- signature batching
def _bodies(ident, n):
    return [Tx.body(ident.name, (DagLedger.GENESIS,), "telemetry", {"i": i}, float(i)) for i in range(n)], [(DagLedger.GENESIS,)] * n


@pytest.mark.parametrize("n", [1, 2, 3, 7, 64, 100])
def test_every_leaf_of_every_batch_shape_verifies(n):
    a = Identity("a")
    bodies, _ = _bodies(a, n)
    led = DagLedger(); led.register(a)
    sigs = seal_batch(a, bodies)
    txs = [Tx(__import__("gridos.l2_mesh.crypto", fromlist=["sha3"]).sha3(b + a.public), "a", (DagLedger.GENESIS,), "telemetry", {"i": i}, float(i), s) for i, (b, s) in enumerate(zip(bodies, sigs))]
    for t in txs:
        led.add(t)
    assert len(led.txs) == n and led.stats["sigs_verified"] == 1 and led.stats["batch_proofs_checked"] == n


def _mk(a, i, sig):
    from gridos.l2_mesh.crypto import sha3
    b = Tx.body(a.name, (DagLedger.GENESIS,), "telemetry", {"i": i}, float(i))
    return Tx(sha3(b + a.public), a.name, (DagLedger.GENESIS,), "telemetry", {"i": i}, float(i), sig)


def test_batch_proofs_cannot_be_moved_to_other_content_other_keys_or_other_batch_sizes():
    a, evil = Identity("a"), Identity("a")
    bodies, _ = _bodies(a, 8)
    sigs = seal_batch(a, bodies)
    led = DagLedger(); led.register(a)
    with pytest.raises(LedgerError, match="bad signature"):
        led.add(_mk(a, 99, sigs[3]))                                                      # proof of leaf 3 on different content
    swapped = _mk(a, 3, sigs[4])
    with pytest.raises(LedgerError, match="bad signature"):
        led.add(swapped)                                                                  # proof of another leaf
    led2 = DagLedger(); led2.register(evil)
    with pytest.raises(LedgerError):
        led2.add(_mk(evil, 3, sigs[3]))                                                   # attacker's key, victim's batch
    tampered = bytearray(sigs[3]); tampered[7] ^= 1                                       # claim a different batch size N
    with pytest.raises(LedgerError, match="bad signature"):
        led.add(_mk(a, 3, bytes(tampered)))
    assert led.add(_mk(a, 3, sigs[3]))


def test_merkle_proofs_roundtrip():
    import hashlib
    leaves = [hashlib.sha3_256(bytes([i])).digest() for i in range(13)]
    lv = merkle_levels(leaves)
    for i in range(13):
        assert root_from(leaves[i], proof_for(lv, i)) == lv[-1][0]


def test_batching_cuts_signature_work_and_verification_time():
    a = Identity("a")
    n = 512
    bodies, _ = _bodies(a, n)
    t0 = time.perf_counter()
    indiv = [Tx.create(a, [DagLedger.GENESIS], "telemetry", {"i": i}, float(i)) for i in range(n)]
    sign_ind = time.perf_counter() - t0
    t0 = time.perf_counter(); sigs = seal_batch(a, bodies); sign_b = time.perf_counter() - t0
    batched = [_mk(a, i, s) for i, s in enumerate(sigs)]
    ver_ind = ver_b = float("inf")
    for _ in range(3):                    # best of 3: one scheduler hiccup on a shared CI runner must not flip a timing comparison
        l1 = DagLedger(); l1.register(a); l2 = DagLedger(); l2.register(a)
        t0 = time.perf_counter()
        for t in indiv:
            l1.add(t)
        ver_ind = min(ver_ind, time.perf_counter() - t0)
        t0 = time.perf_counter()
        for t in batched:
            l2.add(t)
        ver_b = min(ver_b, time.perf_counter() - t0)
        assert l1.stats["sigs_verified"] == n and l2.stats["sigs_verified"] == 1
    assert sign_b < sign_ind / 5 and ver_b < ver_ind
