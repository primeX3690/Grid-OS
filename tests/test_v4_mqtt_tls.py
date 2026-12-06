"""MQTT over TLS against a real broker (mosquitto): verified server certificate, host-name check, mutual TLS, no silent plaintext fallback."""
import datetime
import json
import shutil
import socket
import ssl
import subprocess
import time

import pytest

from gridos.l1_twin.telemetry import MQTTDriver, MqttTls

pytestmark = pytest.mark.skipif(shutil.which("mosquitto") is None, reason="mosquitto not installed")
pytest.importorskip("paho.mqtt.client")


def _pki(tmp):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    import ipaddress

    def key():
        return ec.generate_private_key(ec.SECP256R1())

    def name(cn):
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    def pem_key(k):
        return k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption())

    now = datetime.datetime.now(datetime.timezone.utc)

    def make(cn, issuer_name, issuer_key, k, ca=False, san=None):
        b = (x509.CertificateBuilder().subject_name(name(cn)).issuer_name(issuer_name).public_key(k.public_key()).serial_number(x509.random_serial_number())
             .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=2))
             .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True))
        if san:
            b = b.add_extension(x509.SubjectAlternativeName(san), critical=False)
        return b.sign(issuer_key, hashes.SHA256())

    ca_k, ca2_k, srv_k, cli_k = key(), key(), key(), key()
    ca = make("gridos-test-ca", name("gridos-test-ca"), ca_k, ca_k, ca=True)
    ca2 = make("other-ca", name("other-ca"), ca2_k, ca2_k, ca=True)
    srv = make("localhost", ca.subject, ca_k, srv_k, san=[x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))])
    srv_wrongname = make("broker.example", ca.subject, ca_k, srv_k, san=[x509.DNSName("broker.example")])
    cli = make("device-1", ca.subject, ca_k, cli_k)
    import os
    os.chmod(tmp, 0o755)                                 # mosquitto drops to its own user when started as root: it must be able to read the throw-away test keys

    def w(n, data):
        (tmp / n).write_bytes(data)
        os.chmod(tmp / n, 0o644)
        return str(tmp / n)

    pem = lambda c: c.public_bytes(serialization.Encoding.PEM)
    return {"ca": w("ca.pem", pem(ca)), "ca2": w("ca2.pem", pem(ca2)), "srv": w("srv.pem", pem(srv)), "srv_key": w("srv.key", pem_key(srv_k)),
            "srv_bad": w("srv_bad.pem", pem(srv_wrongname)), "cli": w("cli.pem", pem(cli)), "cli_key": w("cli.key", pem_key(cli_k))}


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _broker(tmp, pki, port, certfile, require_client_cert=False):
    conf = tmp / f"m{port}.conf"
    conf.write_text(f"listener {port} 127.0.0.1\nallow_anonymous true\ncafile {pki['ca']}\ncertfile {certfile}\nkeyfile {pki['srv_key']}\n"
                    f"require_certificate {'true' if require_client_cert else 'false'}\ntls_version tlsv1.2\n")
    p = subprocess.Popen(["mosquitto", "-c", str(conf)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close(); return p
        except OSError:
            time.sleep(0.1)
    p.kill(); pytest.skip("mosquitto did not start")


@pytest.fixture()
def env():
    import pathlib
    import tempfile
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="gridos-tls-"))          # not pytest's tmp_path: its parents are 0700 and the broker may run as another user
    pki = _pki(tmp)
    procs = []
    yield pki, tmp, procs
    for p in procs:
        p.kill(); p.wait()
    shutil.rmtree(tmp, ignore_errors=True)


def _publish_via_driver(host_port, tls, topic, payload):
    import paho.mqtt.client as mqtt
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); ctx.load_verify_locations(tls.ca_certs)
    if tls.certfile:
        ctx.load_cert_chain(tls.certfile, tls.keyfile)
    c.tls_set_context(ctx); c.connect("127.0.0.1", host_port); c.loop_start()
    time.sleep(0.2); c.publish(topic, json.dumps(payload), qos=1).wait_for_publish(3); c.loop_stop(); c.disconnect()


def test_tls_delivers_telemetry_with_a_verified_broker(env):
    pki, tmp, procs = env
    port = _free_port(); procs.append(_broker(tmp, pki, port, pki["srv"]))
    tls = MqttTls(ca_certs=pki["ca"])
    drv = MQTTDriver("localhost", port=port, tls=tls, require_tls=True)
    try:
        time.sleep(0.3)
        _publish_via_driver(port, tls, "gridos/telemetry/f1", {"point": "f1.p", "value": 1234.5, "ts": 1.0})
        deadline = time.time() + 3
        got = []
        while not got and time.time() < deadline:
            got = drv.read(); time.sleep(0.05)
        assert [(m.point if hasattr(m, "point") else m.name, m.value) for m in got] == [("f1.p", 1234.5)]
    finally:
        drv.close()


def test_unknown_ca_wrong_hostname_and_plaintext_are_refused(env):
    pki, tmp, procs = env
    port = _free_port(); procs.append(_broker(tmp, pki, port, pki["srv"]))
    with pytest.raises(ssl.SSLError):
        MQTTDriver("localhost", port=port, tls=MqttTls(ca_certs=pki["ca2"]))                     # broker certificate not signed by the pinned CA
    port2 = _free_port(); procs.append(_broker(tmp, pki, port2, pki["srv_bad"]))
    with pytest.raises(ssl.SSLCertVerificationError):
        MQTTDriver("localhost", port=port2, tls=MqttTls(ca_certs=pki["ca"]))                     # right CA, certificate is for another host name
    with pytest.raises(ValueError, match="require_tls"):
        MQTTDriver("localhost", port=port, require_tls=True)                                     # no silent plaintext fallback
    with pytest.raises(Exception):
        d = MQTTDriver("localhost", port=port)                                                   # plaintext client against a TLS listener never delivers
        try:
            time.sleep(0.5)
            raise ConnectionError("plaintext session was not established") if not d._c.is_connected() else AssertionError("plaintext connection accepted")
        finally:
            d.close()


def test_mutual_tls_requires_a_client_certificate(env):
    pki, tmp, procs = env
    port = _free_port(); procs.append(_broker(tmp, pki, port, pki["srv"], require_client_cert=True))
    with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
        d = MQTTDriver("localhost", port=port, tls=MqttTls(ca_certs=pki["ca"]))                  # no client certificate
        time.sleep(0.5)
        if not d._c.is_connected():
            d.close(); raise ConnectionError("broker refused the session")
    ok = MQTTDriver("localhost", port=port, tls=MqttTls(ca_certs=pki["ca"], certfile=pki["cli"], keyfile=pki["cli_key"]))
    try:
        time.sleep(0.5)
        assert ok._c.is_connected()
    finally:
        ok.close()
