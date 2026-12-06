"""V4 layer 2: dual-path trust (fast DID/HMAC, slow DAG settlement) and multi-jurisdiction data isolation."""
import threading
import time

import pytest

from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.dag import DagLedger
from gridos.l2_mesh.did_zkp import DidRegistry, did_of, issue_credential
from gridos.l2_mesh.dualpath import DeviceClient, DualPlane, FastPath, FastPathDenied, Message, SlowPath
from gridos.l2_mesh.jurisdiction import AccessDenied, AuditLog, Classification, DataVault, Rule


def _world(scopes=("telemetry", "setpoint"), ttl=300.0):
    reg = DidRegistry()
    gw, ca, dev = Identity("gw"), Identity("ca"), Identity("dev1")
    reg.register(gw); reg.register(ca); reg.register(dev)
    cred = issue_credential(ca, did_of(dev.public), {"scopes": list(scopes), "class": "inverter"}, 0.0, 10_000.0, "cred-1")
    fp = FastPath(gw, reg, session_ttl_s=ttl)
    client = DeviceClient(dev, cred, gw.public)
    client.finish(fp.accept(client.hello(), 100.0))
    return reg, gw, ca, dev, fp, client


# ---------------------------------------------------------------------------------------------------------------- fast path
def test_handshake_and_message_authentication_within_the_fast_budget():
    reg, gw, ca, dev, fp, c = _world()
    t0 = time.perf_counter()
    c2 = DeviceClient(dev, c.credential, gw.public)
    c2.finish(fp.accept(c2.hello(), 100.0))
    handshake = time.perf_counter() - t0
    assert handshake < 0.050
    lat = []
    for i in range(500):
        a = fp.verify(c2.did, c2.seal("telemetry", b"p=1234"), 101.0 + i * 0.001)
        lat.append(a.latency_s)
    lat.sort()
    assert lat[int(0.99 * len(lat))] < 0.050
    assert lat[len(lat) // 2] < 0.002                       # per message it is a MAC, not a signature


def test_fast_path_rejects_forgery_replay_scope_and_expiry():
    reg, gw, ca, dev, fp, c = _world(scopes=("telemetry",), ttl=60.0)
    m = c.seal("telemetry", b"x")
    assert fp.verify(c.did, m, 101.0).action == "telemetry"
    with pytest.raises(FastPathDenied, match="replayed"):
        fp.verify(c.did, m, 101.0)
    with pytest.raises(FastPathDenied, match="bad tag"):
        fp.verify(c.did, Message(m.counter + 1, m.action, b"tampered", m.tag), 101.0)
    with pytest.raises(FastPathDenied, match="outside credential scopes"):
        fp.verify(c.did, c.seal("setpoint", b"p=999"), 101.0)
    with pytest.raises(FastPathDenied, match="expired"):
        fp.verify(c.did, c.seal("telemetry", b"x"), 100.0 + 61)
    assert "replayed or stale counter" in fp.denied


def test_handshake_refuses_wrong_key_wrong_subject_expired_and_revoked_credentials():
    reg, gw, ca, dev, fp, c = _world()
    other = Identity("other"); reg.register(other)
    stolen = DeviceClient(other, c.credential, gw.public)                    # presents someone else's credential
    with pytest.raises(FastPathDenied, match="different subject"):
        fp.accept(stolen.hello(), 100.0)
    impostor = Identity("dev1")                                              # same name, different key: DID is derived from the key
    imp = DeviceClient(impostor, c.credential, gw.public)
    with pytest.raises(FastPathDenied, match="unknown DID"):
        fp.accept(imp.hello(), 100.0)
    late = DeviceClient(dev, c.credential, gw.public)
    with pytest.raises(FastPathDenied, match="outside validity"):
        fp.accept(late.hello(), 20_000.0)
    reg.revoked.add("cred-1")
    with pytest.raises(FastPathDenied, match="revoked"):
        fp.verify(c.did, c.seal("telemetry", b"x"), 101.0)                   # revocation kills the live session at the next message
    again = DeviceClient(dev, c.credential, gw.public)
    with pytest.raises(FastPathDenied, match="revoked"):
        fp.accept(again.hello(), 102.0)


def test_device_rejects_a_forged_gateway():
    reg, gw, ca, dev, fp, c = _world()
    evil = FastPath(Identity("evil"), reg)
    cl = DeviceClient(dev, c.credential, gw.public)
    with pytest.raises(FastPathDenied, match="gateway signature"):
        cl.finish(evil.accept(cl.hello(), 100.0))


# ---------------------------------------------------------------------------------------------------------------- slow path
def test_authorised_actions_are_settled_in_batches_on_the_dag():
    reg, gw, ca, dev, fp, c = _world()
    ledger = DagLedger()
    plane = DualPlane(fp, SlowPath(ledger, gw, window_s=2.0))
    for i in range(40):
        plane.handle(c.did, c.seal("telemetry", f"p={i}".encode()), 101.0 + i * 0.01)
    assert plane.slow.tick(101.5) != [] and plane.slow.tick(102.0) == []       # first tick closes the window; the next one is inside the same window
    for i in range(40):
        plane.handle(c.did, c.seal("telemetry", f"q={i}".encode()), 103.0 + i * 0.01)
    ids = plane.slow.tick(104.0)
    assert plane.slow.settled[:40] and len(plane.slow.settled) == 80
    assert len(ids) == 40 and len(ledger.txs) == 80 and ledger.acyclic()
    assert ledger.stats["sigs_verified"] == 2                      # one Ed25519 verification per window, not per event
    assert plane.slow.overflow == 0


def test_window_must_be_one_to_five_seconds():
    reg, gw, *_ = _world()
    for bad in (0.1, 0.99, 5.1, 60):
        with pytest.raises(ValueError):
            SlowPath(DagLedger(), gw, window_s=bad)
    SlowPath(DagLedger(), gw, window_s=1.0); SlowPath(DagLedger(), gw, window_s=5.0)


def test_a_blocked_ledger_does_not_delay_control_decisions():
    reg, gw, ca, dev, fp, c = _world()
    ledger = DagLedger()
    gate = threading.Event()
    real_add = ledger.add

    def stuck_add(*a, **k):
        gate.wait(3.0)                                              # the settlement backend hangs
        return real_add(*a, **k)

    ledger.add = stuck_add
    plane = DualPlane(fp, SlowPath(ledger, gw, window_s=2.0))
    plane.handle(c.did, c.seal("telemetry", b"seed"), 101.0)
    th = threading.Thread(target=plane.slow.flush, args=(102.0,), daemon=True)
    th.start()
    time.sleep(0.05)                                                # flush is now stuck inside ledger.add
    t0 = time.perf_counter()
    for i in range(300):
        plane.handle(c.did, c.seal("telemetry", b"x"), 102.0 + i * 0.001)
    elapsed = time.perf_counter() - t0
    gate.set(); th.join(5)
    assert plane.p99_s() < 0.050 and elapsed < 1.0
    assert len(plane.slow.queue) == 300                             # new events wait for the next window; nothing was lost or blocked


def test_queue_overflow_is_counted_not_hidden_and_never_blocks():
    reg, gw, ca, dev, fp, c = _world()
    sp = SlowPath(DagLedger(), gw, window_s=2.0, capacity=10)
    plane = DualPlane(fp, sp)
    for i in range(25):
        plane.handle(c.did, c.seal("telemetry", b"x"), 101.0)
    assert len(sp.queue) == 10 and sp.overflow == 15


# ---------------------------------------------------------------------------------------------------------------- jurisdictions
def _vault():
    t = [1_000.0]
    rules = [Rule("IN", "EU", Classification.PERSONAL, "aggregate", "AGR-IN-EU-1", 10_000.0, k_min=5),
             Rule("IN", "EU", Classification.CRITICAL, "anonymise", "AGR-IN-EU-2", 10_000.0),
             Rule("IN", "SA", Classification.PERSONAL, "none", "AGR-BAD", 10_000.0),
             Rule("IN", "NG", Classification.PERSONAL, "aggregate", "AGR-OLD", 500.0)]
    v = DataVault(b"M" * 32, ["IN", "EU", "SA", "NG"], rules, now=lambda: t[0])
    for i in range(8):
        v.put("IN", f"m{i}", {"meter_id": f"M{i}", "customer": f"c{i}", "kwh": 10.0 + i, "ts": 1_700_000_123 + i, "lat": 26.7612 + i / 1000, "lon": 83.37}, Classification.PERSONAL)
    v.put("IN", "grid1", {"id": "sub-7", "mw": 120.5, "ts": 1_700_000_999, "lat": 26.76, "lon": 83.37}, Classification.CRITICAL)
    return v, t


def test_partitions_have_separate_keys_and_cross_reads_are_denied_and_logged():
    v, _ = _vault()
    assert v.partition_key("IN") != v.partition_key("EU")
    assert v.get("IN", "IN", "m0", "billing")["kwh"] == 10.0
    with pytest.raises(AccessDenied):
        v.get("EU", "IN", "m0", "curiosity")
    s = v.store["IN"]["m0"]
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    with pytest.raises(InvalidTag):
        AESGCM(v.partition_key("EU")).decrypt(s.nonce, s.ct, DataVault._aad("IN", s.classification, "m0"))        # the EU key does not open IN data
    with pytest.raises(InvalidTag):
        AESGCM(v.partition_key("IN")).decrypt(s.nonce, s.ct, DataVault._aad("IN", Classification.PUBLIC, "m0"))   # nor does a relabelled classification
    assert v.audit.entries[-1]["e"]["result"] == "deny:cross-jurisdiction"


def test_only_agreed_transforms_cross_the_border():
    v, t = _vault()
    out = v.transfer("IN", "EU", [f"m{i}" for i in range(8)], "regional forecasting")
    assert out["transform"] == "aggregate" and out["data"]["n"] == 8 and out["data"]["sum_kwh"] == pytest.approx(sum(10.0 + i for i in range(8)))
    assert "customer" not in str(out) and "meter_id" not in str(out)
    with pytest.raises(AccessDenied, match="k-anonymity"):
        v.transfer("IN", "EU", ["m0", "m1", "m2"], "re-identification attempt")
    anon = v.transfer("IN", "EU", ["grid1"], "interconnector planning")["data"][0]
    assert "id" not in anon and anon["ts"] % 3600 == 0 and anon["lat"] == 26.8
    with pytest.raises(AccessDenied, match="raw"):
        v.transfer("IN", "SA", ["m0", "m1", "m2", "m3", "m4"], "bulk copy")                        # a rule that would allow raw personal data is refused
    t[0] = 2_000.0                                                                                      # the IN->NG agreement expired at 500
    with pytest.raises(AccessDenied, match="no valid agreement"):
        v.transfer("IN", "NG", [f"m{i}" for i in range(8)], "expired agreement")


def test_unlisted_flow_is_denied_by_default():
    v, _ = _vault()
    v.put("EU", "e1", {"mw": 1.0}, Classification.INTERNAL)
    with pytest.raises(AccessDenied, match="no valid agreement"):
        v.transfer("EU", "IN", ["e1"], "anything")


def test_audit_log_detects_tampering():
    v, _ = _vault()
    v.transfer("IN", "EU", [f"m{i}" for i in range(6)], "x")
    assert v.audit.verify()
    v.audit.entries[3]["e"]["result"] = "allow"
    assert not v.audit.verify()
    v2, _ = _vault()
    del v2.audit.entries[2]
    assert not v2.audit.verify()
