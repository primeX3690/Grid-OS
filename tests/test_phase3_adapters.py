"""Live adapter on real sockets (loopback Modbus-TCP + mTLS), edge resilience, safe-mode fallback, OT security guardrails."""
import datetime
import json
import random
import socket
import ssl
import struct
import threading
import time

import pytest

from gridos import native_bridge as nb
from gridos.adapters import EdgeUplink, LiveFieldAdapter, MonotonicClock, ReconnectPolicy, SimulationAdapter, TcpTransport, TransportError
from gridos.adapters import ot_security as ots
from gridos.l1_twin.pal import CommandGate, PointMap, PointSpec, Quality
from gridos.l4_ai.safe_mode import Mode, SafeModeSupervisor

PMAP = PointMap([
    PointSpec("feeder_kw", "analog", "kW", 0, 5000, bindings={"modbus": {"address": 0, "type": "u16", "scale": 0.1}}),
    PointSpec("tap", "analog", "step", -16, 16, writable=True, cmd_lo=-16, cmd_hi=16, max_step=2, bindings={"modbus": {"address": 5, "type": "s16"}}),
])


class FakeRtu(threading.Thread):
    """Minimal Modbus-TCP slave (FC3, FC6) on loopback; can drop the connection on demand."""

    def __init__(self, ssl_ctx=None):
        super().__init__(daemon=True)
        self.regs = {0: 12345, 5: 0}
        self.srv = socket.socket(); self.srv.bind(("127.0.0.1", 0)); self.srv.listen(4)
        self.port = self.srv.getsockname()[1]
        self.ctx, self.stop, self.drop = ssl_ctx, False, False
        self.srv.settimeout(0.2)

    def run(self):
        while not self.stop:
            try:
                c, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                if self.ctx:
                    c = self.ctx.wrap_socket(c, server_side=True)
                c.settimeout(0.5)
                buf = b""
                while not self.stop and not self.drop:
                    try:
                        d = c.recv(256)
                    except socket.timeout:
                        continue
                    if not d:
                        break
                    buf += d
                    frames, used = nb.modbus_decode_frames(buf); buf = buf[used:]
                    for tid, unit, fc, body in frames:
                        if fc == 3:
                            a, n = struct.unpack(">HH", body)
                            data = bytes([2 * n]) + b"".join(struct.pack(">H", self.regs.get(a + i, 0) & 0xFFFF) for i in range(n))
                            c.sendall(nb.modbus_encode(tid, unit, 3, data))
                        elif fc == 6:
                            a, v = struct.unpack(">HH", body); self.regs[a] = v
                            c.sendall(nb.modbus_encode(tid, unit, 6, body))
                c.close()
                self.drop = False
            except (OSError, ssl.SSLError):
                pass


@pytest.fixture
def rtu():
    r = FakeRtu(); r.start(); yield r; r.stop = True; r.srv.close()


def test_live_adapter_reads_and_writes_over_a_real_socket(rtu):
    a = LiveFieldAdapter(PMAP, TcpTransport("127.0.0.1", rtu.port), [(0, 1), (5, 1)], operation_mode="CLOSED_LOOP")
    s = {x.point: x for x in a.poll()}
    assert s["feeder_kw"].value == pytest.approx(1234.5) and s["feeder_kw"].quality is Quality.GOOD and a.health()["connected"]
    gate = CommandGate(PMAP, "CLOSED_LOOP")
    a.write(gate.authorise("tap", 2, 100.0))
    assert rtu.regs[5] == 2
    assert {x.point: x.value for x in a.poll()}["tap"] == 2
    a.close()


def test_connection_loss_is_contained_and_reconnects_with_jitter(rtu):
    pol = ReconnectPolicy(base_s=0.01, cap_s=0.05, rng=random.Random(1))
    a = LiveFieldAdapter(PMAP, TcpTransport("127.0.0.1", rtu.port, timeout=0.3), [(0, 1)], policy=pol, io_timeout=0.3)
    assert a.poll()
    rtu.drop = True; time.sleep(0.8)                                     # peer closes
    out = a.poll()                                                       # must not raise
    assert out == [] and not a.health()["connected"] and a.errors >= 1
    ok = []
    for _ in range(200):
        ok = a.poll()
        if ok:
            break
        time.sleep(0.01)
    assert ok and a.health()["connected"] and a.health()["retry_attempt"] == 0


def test_unreachable_device_backs_off_and_never_raises():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()        # closed port
    a = LiveFieldAdapter(PMAP, TcpTransport("127.0.0.1", port, timeout=0.2), [(0, 1)], policy=ReconnectPolicy(base_s=10, cap_s=60, rng=random.Random(3)), operation_mode="CLOSED_LOOP")
    for _ in range(5):
        assert a.poll() == []
    assert a.errors == 1 and a.attempt == 1                                # later polls are inside the backoff window: no connect storm
    with pytest.raises(TransportError):
        a.write(CommandGate(PMAP, "CLOSED_LOOP").authorise("tap", 1, 1.0))


def test_backoff_is_bounded_full_jitter():
    p = ReconnectPolicy(base_s=1.0, cap_s=30.0, rng=random.Random(0))
    ds = [p.delay(n) for n in range(0, 12) for _ in range(50)]
    assert max(ds) <= 30.0 and min(ds) >= 0.0 and len({round(d, 3) for d in ds}) > 100
    assert max(p.delay(0) for _ in range(200)) <= 1.0 and max(p.delay(3) for _ in range(200)) > 2.0


def test_monotonic_clock_survives_ntp_step_back():
    seq = iter([100.0, 100.0, 99.0, 50.0, 101.0])
    c = MonotonicClock(lambda: next(seq))
    ts = [c.now() for _ in range(5)]
    assert all(b > a for a, b in zip(ts, ts[1:])) and ts[-1] >= 101.0


def test_store_and_forward_offline_then_ordered_delivery_and_safe_mode(tmp_path):
    t = [1000.0]
    clock = MonotonicClock(lambda: t[0])
    cloud, up = [], [False]

    def send(rows):
        if not up[0]:
            raise ConnectionError("cellular down")
        cloud.extend(rows)

    ups = EdgeUplink(str(tmp_path / "q.bin"), send, ReconnectPolicy(0.5, 4.0, rng=random.Random(2)), clock, offline_after_s=5.0)
    sup = SafeModeSupervisor({}, link_timeout_s=5.0)
    modes = []
    for k in range(40):                                                   # 40 s outage, 1 sample/s
        t[0] += 1.0
        ups.enqueue({"k": k})
        ups.flush(now=t[0])
        modes.append(sup.step(t[0], {}, link_up=ups.link_up).mode)
    assert ups.backlog == 40 and not ups.link_up and max(modes) >= Mode.DEGRADED          # fail-safe fallback engaged
    up[0] = True; t[0] += 10.0
    assert ups.flush(now=t[0] + 10.0) == 40 and ups.backlog == 0
    assert [r["k"] for r in cloud] == list(range(40)) and [r["_ts"] for r in cloud] == sorted(r["_ts"] for r in cloud)
    assert ups.link_up


def test_backlog_survives_process_restart(tmp_path):
    p = str(tmp_path / "q.bin")
    u1 = EdgeUplink(p, lambda rows: (_ for _ in ()).throw(OSError("down")))
    for k in range(5):
        u1.enqueue({"k": k})
    del u1
    got = []
    u2 = EdgeUplink(p, lambda rows: got.extend(rows))
    assert u2.backlog == 5 and u2.flush() == 5 and [r["k"] for r in got] == [0, 1, 2, 3, 4]


def test_simulation_adapter_is_a_drop_in():
    a = SimulationAdapter(PMAP, lambda t: {"feeder_kw": 900.0, "tap": 99})                  # tap out of range -> INVALID
    s = {x.point: x for x in a.poll()}
    assert s["feeder_kw"].quality is Quality.GOOD and s["tap"].quality is Quality.INVALID and a.health()["kind"] == "sim"


# ------------------------------------------------------------------ mTLS (real handshake)
def _pki(tmp_path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    now = datetime.datetime.now(datetime.timezone.utc)

    def mk(cn, issuer=None, ca=False, san=None):
        k = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
        b = x509.CertificateBuilder().subject_name(name).issuer_name(issuer[1].subject if issuer else name).public_key(k.public_key()).serial_number(x509.random_serial_number())
        b = b.not_valid_before(now - datetime.timedelta(minutes=1)).not_valid_after(now + datetime.timedelta(days=1)).add_extension(x509.BasicConstraints(ca=ca, path_length=None), True)
        if san:
            b = b.add_extension(x509.SubjectAlternativeName([x509.IPAddress(__import__("ipaddress").ip_address(san))]), False)
        c = b.sign(issuer[0] if issuer else k, hashes.SHA256())
        return k, c

    def dump(name, k, c):
        (tmp_path / f"{name}.pem").write_bytes(c.public_bytes(serialization.Encoding.PEM))
        (tmp_path / f"{name}.key").write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        return str(tmp_path / f"{name}.pem"), str(tmp_path / f"{name}.key")
    ca = mk("ca", ca=True); rogue = mk("rogue-ca", ca=True)
    srv = mk("rtu", ca, san="127.0.0.1"); cli = mk("scada", ca); bad = mk("evil", rogue)
    return {"ca": dump("ca", *ca)[0], "srv": dump("srv", *srv), "cli": dump("cli", *cli), "bad": dump("bad", *bad)}


def test_mutual_tls_requires_valid_client_certificate(tmp_path):
    pki = _pki(tmp_path)
    r = FakeRtu(ots.server_context(*pki["srv"], pki["ca"])); r.start()
    try:
        good = LiveFieldAdapter(PMAP, TcpTransport("127.0.0.1", r.port, ots.client_context(*pki["cli"], pki["ca"]), timeout=2.0), [(0, 1)], io_timeout=2.0)
        assert good.poll() and good.health()["connected"]
        bad = LiveFieldAdapter(PMAP, TcpTransport("127.0.0.1", r.port, ots.client_context(*pki["bad"], pki["ca"]), timeout=2.0), [(0, 1)], io_timeout=1.0)
        assert bad.poll() == [] and not bad.health()["connected"]                            # cert from an untrusted CA is refused
        plain = socket.create_connection(("127.0.0.1", r.port), 1.0); plain.sendall(nb.modbus_encode(1, 1, 3, struct.pack(">HH", 0, 1))); plain.settimeout(1.0)
        try:
            assert plain.recv(64) == b""                                                       # plaintext Modbus is not answered
        except (OSError, ConnectionError):
            pass
    finally:
        r.stop = True; r.srv.close()


# ------------------------------------------------------------------ guardrails + audit
def _guard(tmp_path, now=lambda: 1000.0):
    return ots.ActuationGuard(CommandGate(PMAP, "CLOSED_LOOP"), ots.AuditChain(str(tmp_path / "audit.jsonl"), b"k" * 32), clock=now)


def test_default_is_read_only_and_arming_needs_engineer(tmp_path):
    g = _guard(tmp_path)
    with pytest.raises(ots.AuthzError, match="read-only"):
        g.authorise("op1", "operator", "setpoint", "tap", 1)
    with pytest.raises(ots.AuthzError):
        g.arm("op1", "operator")
    g.arm("eng1", "engineer", 600)
    assert g.authorise("op1", "operator", "setpoint", "tap", 1).value == 1


def test_role_limits_automatic_actors_dual_control_and_expiry(tmp_path):
    t = [1000.0]
    g = _guard(tmp_path, lambda: t[0]); g.arm("eng1", "engineer", 600)
    with pytest.raises(ots.AuthzError, match="role viewer"):
        g.authorise("v", "viewer", "setpoint", "tap", 1)
    with pytest.raises(ots.AuthzError, match="may not issue"):
        g.authorise("op", "operator", "protection_setting", "tap", 1)
    with pytest.raises(ots.AuthzError, match="automatic"):
        g.authorise("bot", "operator", "breaker", "tap", 1, automatic=True)
    with pytest.raises(ots.AuthzError, match="dual control"):
        g.authorise("op", "operator", "breaker", "tap", 1)
    with pytest.raises(ots.AuthzError, match="dual control"):
        g.authorise("op", "operator", "breaker", "tap", 1, cosigner=("op", "operator"))     # same person twice
    assert g.authorise("op", "operator", "breaker", "tap", 1, cosigner=("op2", "operator")).value == 1
    with pytest.raises(ots.AuthzError, match="step"):                                         # CommandGate engineering limit still applies
        g.authorise("op", "operator", "setpoint", "tap", 9)
    t[0] += 601
    with pytest.raises(ots.AuthzError, match="read-only"):                                    # arming expires by itself
        g.authorise("op", "operator", "setpoint", "tap", 2)


def test_central_command_refused_when_link_cannot_meet_deadline(tmp_path):
    g = ots.ActuationGuard(CommandGate(PMAP), ots.AuditChain(str(tmp_path / "a.jsonl"), b"k" * 32), clock=lambda: 1.0, link="narrowband_rf_mesh")
    g.arm("e", "engineer")
    with pytest.raises(ots.AuthzError, match="local controller"):
        g.authorise("op", "operator", "breaker", "tap", 1, cosigner=("op2", "operator"))


def test_audit_chain_detects_edit_delete_reorder_and_forgery(tmp_path):
    key = b"s" * 32
    p = str(tmp_path / "a.jsonl")
    a = ots.AuditChain(p, key)
    for i in range(5):
        a.append({"i": i, "who": "op"})
    assert a.verify() == (True, 5)
    lines = open(p, "rb").read().splitlines()
    open(p, "wb").write(b"\n".join(lines[:2] + [lines[2].replace(b'"i": 2', b'"i": 9')] + lines[3:]) + b"\n")
    assert not ots.AuditChain.verify(a)[0]
    open(p, "wb").write(b"\n".join(lines[:2] + lines[3:]) + b"\n")                           # delete one line
    assert not a.verify()[0]
    open(p, "wb").write(b"\n".join([lines[1], lines[0]] + lines[2:]) + b"\n")                # reorder
    assert not a.verify()[0]
    with pytest.raises(ValueError):
        ots.AuditChain(p, key)                                                                # refuses to extend a corrupt log
    # attacker without the key rebuilds a self-consistent chain: hashes match but the HMAC seal does not
    forged = []
    prev = ots.AuditChain.GENESIS
    import hashlib
    for i in range(3):
        rec = {"i": i}; body = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()
        h = hashlib.sha256(prev.encode() + body).hexdigest()
        forged.append(json.dumps({"rec": rec, "prev": prev, "hash": h, "seal": "00" * 32}).encode()); prev = h
    q = str(tmp_path / "f.jsonl"); open(q, "wb").write(b"\n".join(forged) + b"\n")
    with pytest.raises(ValueError):
        ots.AuditChain(q, key)
