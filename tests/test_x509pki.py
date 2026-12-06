import random
import shutil
import subprocess

import pytest
from cryptography import x509
from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.mesh import MeshNetwork
from gridos.l2_mesh.pki import PkiError
from gridos.l2_mesh.x509pki import X509Authority, X509Certificate, X509TrustStore


@pytest.fixture
def pki():
    root = X509Authority("root")
    ica = X509Authority("ica", parent=root, now=0.0)
    return root, ica, X509TrustStore({"root": root.ident.public})


def test_certificates_are_standard_x509_with_the_right_constraints(pki):
    root, ica, ts = pki
    n = Identity("n1")
    c = ica.issue("n1", n.public, "node", now=0.0, valid_s=100.0)
    x = x509.load_der_x509_certificate(c.der)
    assert x.version == x509.Version.v3 and x.signature_algorithm_oid.dotted_string == "1.3.101.112"          # Ed25519
    bc = x.extensions.get_extension_for_class(x509.BasicConstraints)
    assert bc.critical and not bc.value.ca
    assert ica.cert.x.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
    assert x.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.UniformResourceIdentifier) == ["gridos:node/n1"]
    assert c.role == "node" and ica.cert.role == "ca" and c.public == n.public and c.issuer == "ica" and c.subject == "n1" and len(c.fingerprint) == 64


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl not installed")
def test_openssl_verifies_the_same_chain(pki, tmp_path):
    root, ica, ts = pki
    now = __import__("time").time()
    r2 = X509Authority("root2", now=now - 100)
    i2 = X509Authority("ica2", parent=r2, now=now - 100)
    leaf = i2.issue("n1", Identity("n1").public, "node", now=now - 100, valid_s=1e6)
    (tmp_path / "root.pem").write_bytes(r2.cert.pem()); (tmp_path / "ica.pem").write_bytes(i2.cert.pem()); (tmp_path / "leaf.pem").write_bytes(leaf.pem())
    p = subprocess.run(["openssl", "verify", "-CAfile", str(tmp_path / "root.pem"), "-untrusted", str(tmp_path / "ica.pem"), str(tmp_path / "leaf.pem")], capture_output=True, text=True)
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout + p.stderr


def test_chain_to_a_trusted_root_verifies_and_every_failure_mode_is_refused(pki):
    root, ica, ts = pki
    n = Identity("n1")
    cert = ica.issue("n1", n.public, "node", now=0.0, valid_s=100.0)
    ts.verify(cert, [ica.cert], now=50.0)
    for bad_now in (200.0, -5.0):
        with pytest.raises(PkiError, match="validity"):
            ts.verify(cert, [ica.cert], now=bad_now)
    with pytest.raises(PkiError, match="no CA certificate"):
        ts.verify(cert, [], now=50.0)
    rogue = X509Authority("rogue")
    with pytest.raises(PkiError):
        ts.verify(rogue.issue("n1", n.public, "node"), [rogue.cert], now=1.0)
    with pytest.raises(PkiError, match="not a node"):
        ts.verify(ica.cert, [ica.cert], now=1.0)
    other = Identity("x")                                                      # same signature, swapped key -> bad signature
    forged = ica.issue("n1", other.public, "node", now=0.0, valid_s=100.0)
    raw = bytearray(cert.der)
    pos = raw.find(n.public)
    raw[pos:pos + 32] = other.public
    with pytest.raises(PkiError, match="bad signature"):
        ts.verify(X509Certificate(bytes(raw)), [ica.cert], now=1.0)


def test_a_node_certificate_cannot_act_as_a_ca(pki):
    root, ica, ts = pki
    mid = Identity("mid")
    mid_cert = ica.issue("mid", mid.public, "node", now=0.0, valid_s=1e6)               # CA:FALSE
    from gridos.l2_mesh.x509pki import X509Authority as A
    fake = A.__new__(A); fake.name, fake.ident, fake.revoked, fake.crl_number, fake.parent, fake.cert = "mid", mid, {}, 0, ica, mid_cert
    victim = fake.issue("v", Identity("v").public, "node", now=0.0, valid_s=1e6)
    with pytest.raises(PkiError, match="no CA certificate|not allowed"):
        ts.verify(victim, [mid_cert, ica.cert], now=1.0)


def test_revocation_and_crl_replay(pki):
    root, ica, ts = pki
    c = ica.issue("n1", Identity("n1").public, "node", now=0.0, valid_s=1e6)
    ts.verify(c, [ica.cert], 1.0)
    crl = ica.revoke(c.serial)
    assert ts.apply_crl(crl, ica.cert)
    with pytest.raises(PkiError, match="revoked"):
        ts.verify(c, [ica.cert], 1.0)
    assert not ts.apply_crl(crl, ica.cert)
    rogue = X509Authority("ica")                                                   # same name, different key: its CRL must not verify under ica's cert
    assert not ts.apply_crl(rogue.revoke(12345), ica.cert)
    from gridos.l2_mesh.x509pki import X509Crl
    assert not ts.apply_crl(X509Crl(b"\x30\x00"), ica.cert)
    other = X509Authority("ica2", parent=root)
    sub = X509Authority("sub", parent=other); sub2 = X509Authority("sub2", parent=sub)
    with pytest.raises(PkiError, match="path too long"):
        ts.verify(sub2.issue("n9", Identity("n9").public, "node"), [sub2.cert, sub.cert, other.cert], now=1.0)


def test_mutated_der_never_verifies_and_never_crashes(pki):
    root, ica, ts = pki
    c = ica.issue("n1", Identity("n1").public, "node", now=0.0, valid_s=1e6)
    rng, accepted = random.Random(3), 0
    for _ in range(400):
        raw = bytearray(c.der)
        for _ in range(rng.randint(1, 3)):
            raw[rng.randrange(len(raw))] ^= 1 << rng.randrange(8)
        try:
            ts.verify(X509Certificate(bytes(raw)), [ica.cert], now=1.0)
            accepted += 1
        except PkiError:
            pass
    assert accepted == 0
    for junk in (b"", b"\x00" * 10, bytes(rng.getrandbits(8) for _ in range(300))):
        with pytest.raises(PkiError):
            ts.verify(X509Certificate(junk), [ica.cert], now=1.0)


def test_mesh_runs_on_x509_certificates():
    root = X509Authority("root"); ica = X509Authority("ica", parent=root, now=0.0)
    ts = X509TrustStore({"root": root.ident.public})
    net = MeshNetwork(seed=5, trust_store=ts)
    for n in ("a", "b", "c", "rogue"):
        net.add_node(n)
    for x, y in (("a", "b"), ("b", "c"), ("c", "rogue"), ("a", "c")):
        net.connect(x, y, loss=0.0)
    net.provision(ica, [ica.cert], only=["a", "b", "c"], now=0.0)
    net.discover(now=1.0)
    assert all("b" in n.ledger.keys for n in net.nodes.values() if n.name != "rogue") and "rogue" not in net.nodes["a"].ledger.keys
    net.revoke(ica, net.nodes["b"].cert.serial)
    for i in range(4):
        net.tick(5.0 + i)
    assert all("b" not in n.ledger.keys for n in net.nodes.values())
