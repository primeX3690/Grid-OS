import dataclasses, random
import pytest
from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.dag import DagLedger, LedgerError, Tx
from gridos.l2_mesh.pqc import HybridKEM, SecureChannel, X25519KEM, default_kem
from gridos.l2_mesh.trust import TrustManager
from gridos.sim.scenarios import cyber_attack


def ledger_with(*idents):
    l = DagLedger()
    for i in idents: l.register(i)
    return l


def test_dag_attach_confirm_and_acyclic():
    a = Identity("a"); l = ledger_with(a); rng = random.Random(1); ids = []
    for t in range(12):
        tx = Tx.create(a, l.select_parents(rng), "telemetry", {"key": "f:x", "value": 50.0}, float(t))
        assert l.add(tx); ids.append(tx.tx_id)
    assert l.confirmed(ids[0], 5) and l.acyclic()


def test_tampered_tx_rejected():
    a = Identity("a"); l = ledger_with(a)
    tx = Tx.create(a, [DagLedger.GENESIS], "telemetry", {"value": 1}, 0.0)
    bad = dataclasses.replace(tx, payload={"value": 999})
    with pytest.raises(LedgerError):
        l.add(bad)


def test_unknown_issuer_and_quarantine():
    a, b = Identity("a"), Identity("b"); l = ledger_with(a)
    with pytest.raises(LedgerError):
        l.add(Tx.create(b, [DagLedger.GENESIS], "telemetry", {}, 0.0))
    l.quarantine("a")
    with pytest.raises(LedgerError):
        l.add(Tx.create(a, [DagLedger.GENESIS], "telemetry", {}, 0.0))


def test_orphans_attach_when_parent_arrives():
    a = Identity("a"); l = ledger_with(a)
    p = Tx.create(a, [DagLedger.GENESIS], "telemetry", {"v": 1}, 0.0)
    c = Tx.create(a, [p.tx_id], "telemetry", {"v": 2}, 1.0)
    assert l.add(c) is False and l.add(p) is True and c.tx_id in l.txs


def test_kem_roundtrip_and_channel():
    kem = default_kem()
    pk, sk = kem.keygen(); ct, ss = kem.encaps(pk)
    assert kem.decaps(sk, ct) == ss
    ch_a, ch_b = SecureChannel(ss), SecureChannel(ss)
    assert ch_b.open(ch_a.seal(b"dispatch 120MW", b"hdr"), b"hdr") == b"dispatch 120MW"
    with pytest.raises(Exception):
        ch_b.open(ch_a.seal(b"x", b"hdr"), b"other")


def test_pqc_flag_is_honest():
    kem = default_kem()
    have = False
    for mod in ("oqs", "kyber_py"):
        try:
            __import__(mod); have = True
        except ImportError:
            pass
    assert kem.pqc_active == have


def test_ml_kem_backend_and_hybrid_roundtrip():
    pytest.importorskip("kyber_py")
    from gridos.l2_mesh.pqc import HybridKEM, KyberPyKEM
    k = HybridKEM(KyberPyKEM(), X25519KEM())
    pk, sk = k.keygen(); ct, ss = k.encaps(pk)
    assert k.decaps(sk, ct) == ss and k.pqc_active and "ML-KEM" in k.name


def test_trust_flags_liar_with_robust_stats():
    tm = TrustManager(); bad = None
    for _ in range(5):
        for i in range(6):
            tm.observe(f"n{i}", "f:g", 50.0 + 0.003 * i)
        tm.observe("evil", "f:g", 53.0)
        out = tm.evaluate()
        if out: bad = out; break
    assert bad == ["evil"]


def test_cyber_attack_scenario_end_to_end():
    r = cyber_attack(seconds=60)
    assert r["liar"] in r["detected_at_s"] and r["forger"] in r["detected_at_s"]
    assert not r["wrongly_quarantined"] and r["connectivity"] == 1.0 and r["ledger_acyclic"]


def test_liboqs_backend_when_installed():
    pytest.importorskip("oqs")
    from gridos.l2_mesh.pqc import HybridKEM, LiboqsKEM
    k = HybridKEM(LiboqsKEM(), X25519KEM())
    pk, sk = k.keygen(); ct, ss = k.encaps(pk)
    assert k.decaps(sk, ct) == ss and "ML-KEM-768" in k.name and default_kem().pqc_active
