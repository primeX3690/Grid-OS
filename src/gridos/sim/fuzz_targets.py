"""Fuzz targets for every parser / untrusted-input state machine added or exposed in v0.7."""
from __future__ import annotations

import json
import struct
import zlib

from gridos.cosim import protocol as CP
from gridos.l1_twin import dlms as D
from gridos.l1_twin import iec61850 as I
from gridos.l1_twin.ieee2030_5 import Sep2Server
from gridos.l2_mesh.batch import seal_batch, verify_batch_sig
from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.dag import DagLedger, LedgerError, Tx
from gridos.l2_mesh.pki import CertAuthority, PkiError, TrustStore
from gridos.sim import comms as C
from .fuzz import Target


def _json_fixup(b: bytes) -> bytes:
    """Structure-aware mutation: parse the JSON, replace one random leaf/field by an awkward value, serialise again."""
    import random
    rng = random.Random(zlib.crc32(b))
    d = json.loads(b)
    nasty = [None, -1, 0, 2**63, -2**63, 1e308, float("nan") if False else 1e-308, "", "x" * 300, [], {}, [None], {"a": 1}, True, "\u0000", "../../etc", 10**30]

    def paths(o, pre=()):
        yield pre
        if isinstance(o, dict):
            for k, v in o.items():
                yield from paths(v, pre + (k,))
        elif isinstance(o, list):
            for i, v in enumerate(o):
                yield from paths(v, pre + (i,))
    pl = list(paths(d))
    path = rng.choice(pl)
    if not path:
        return json.dumps(rng.choice(nasty)).encode()
    cur = d
    for k in path[:-1]:
        cur = cur[k]
    if rng.random() < 0.15 and isinstance(cur, dict):
        del cur[path[-1]]
    else:
        cur[path[-1]] = rng.choice(nasty)
    return json.dumps(d).encode()


def _crc_hdlc(b: bytes) -> bytes:
    if len(b) < 8:
        return b
    body = b[1:-3]
    return bytes([b[0]]) + body + struct.pack("!H", C.crc16_x25(body)) + b[-1:]


def _crc_cosim(b: bytes) -> bytes:
    if len(b) < 5:
        return b
    return b[:-4] + struct.pack("!I", zlib.crc32(b[:-4]))


def t_hdlc() -> Target:
    return Target("hdlc_read_response", C.decode_read_response, [C.encode_read_response(7, 1234.5), C.encode_read_response(65535, -3.0, seq=200)], (C.FrameError,), _crc_hdlc)


def t_cosim() -> Target:
    return Target("cosim_frame", CP.decode, [CP.encode(CP.Frame(0, 1, 5, b"payload")), CP.encode(CP.Frame(1, 0, 9))], (CP.FrameError,), _crc_cosim)


def t_goose() -> Target:
    pdu = I.GoosePdu("IED/LLN0$GO$g", 2000, "IED/LLN0$DS", "ID", 1.7e9, 3, 1, 2, [True, 1.5, -4, "s", I.UInt(9), [1, [False]]])
    fr = I.encode_frame(pdu)
    sub = I.GooseSubscriber("IED/LLN0$GO$g")

    def fn(b: bytes):
        try:
            I.decode_frame(b)
        finally:
            sub.receive(b, 0.0)                                             # the subscriber must classify, never raise
        return None
    return Target("goose_frame", fn, [fr, I.encode_frame(pdu, tagged=False)], (I.Iec61850Error,))


def t_dlms_parse() -> Target:
    aarq = D.tlv(D.AARQ, D.tlv(D.T_CTX, D.CTX_LN) + D.tlv(D.T_SAP, b"\x01") + D.tlv(D.T_MECH, D.MECH_LLS) + D.tlv(D.T_AUTHVAL, b"lls-secret"))
    return Target("dlms_parse", D.parse, [aarq, D.tlv(D.GET_RESP, b"\x00" + b"x" * 8)], (D.DlmsError,))


def t_dlms_server() -> Target:
    srv = D.MeterServer(inactivity_s=1e9)
    captured: list = []
    cli = D.MeterClient(lambda b: (captured.append(b), srv.handle(b, 0.0))[1], sap=D.SAP_MGMT, mech=D.MECH_HLS5)
    cli.associate(); cli.get(3, bytes([1, 0, 1, 8, 0, 255])); cli.action(70, bytes([0, 0, 96, 3, 10, 255]), 1)
    seeds = list(captured)

    def fn(b: bytes):
        return srv.handle(b, 1.0)                                          # the meter must never raise, whatever arrives (it may stay silent)
    return Target("dlms_meter_server", fn, seeds, ())


def t_sep2() -> Target:
    srv = Sep2Server()
    ok = (b'<DERStatus xmlns="urn:ieee:std:2030.5:ns"><readingTime>1000</readingTime><stateOfChargeStatus><dateTime>1000</dateTime><value>5000</value></stateOfChargeStatus></DERStatus>', "/edev/0/der/0/ders")
    mup = (b'<MirrorUsagePoint xmlns="urn:ieee:std:2030.5:ns"><mRID>M1</mRID></MirrorUsagePoint>', "/mup")

    def fn(b: bytes):
        srv.put("/edev/0/der/0/ders", b); srv.put("/edev/0/der/0/derg", b); srv.post("/edev", b); srv.post("/rsp", b)
        srv.post("/mup", b); srv.post("/mup/0", b)
        return None
    return Target("sep2_bodies", fn, [ok[0], mup[0], b"<a/>"], ())


def t_batch() -> Target:
    a = Identity("a")
    bodies = [b"body-%d" % i for i in range(5)]
    sigs = seal_batch(a, bodies)

    def fn(b: bytes):
        return verify_batch_sig(a.public, b, bodies[2], set())
    return Target("batch_signature_field", fn, sigs, (), None, 1024)


def t_pki() -> Target:
    root = CertAuthority("root"); ica = CertAuthority("ica", parent=root); ts = TrustStore({"root": root.ident.public})
    cert = ica.issue("n1", Identity("n1").public, "node", 0.0, 1e6)
    from gridos.l2_mesh.pki import Certificate

    def fn(b: bytes):
        try:
            d = json.loads(b)
            c = Certificate(str(d["s"]), bytes.fromhex(d["k"]), str(d["r"]), int(d["n"]), str(d["i"]), float(d["b"]), float(d["a"]), bytes.fromhex(d["g"]))
        except (ValueError, KeyError, TypeError, OverflowError):
            return None
        ts.verify(c, [ica.cert], 1.0)
        return True
    seed = json.dumps({"s": cert.subject, "k": cert.public.hex(), "r": cert.role, "n": cert.serial, "i": cert.issuer, "b": cert.not_before, "a": cert.not_after, "g": cert.sig.hex()}).encode()
    return Target("pki_certificate", fn, [seed], (PkiError,), _json_fixup)


def t_x509() -> Target:
    from gridos.l2_mesh.x509pki import X509Authority, X509Certificate, X509TrustStore
    root = X509Authority("root"); ica = X509Authority("ica", parent=root); ts = X509TrustStore({"root": root.ident.public})
    cert = ica.issue("n1", Identity("n1").public, "node", 0.0, 1e6)

    def fn(b: bytes):
        ts.verify(X509Certificate(b), [ica.cert], 1.0)
        return True
    return Target("x509_certificate_der", fn, [cert.der], (PkiError,), None, 2048)


def t_ledger() -> Target:
    a = Identity("a")
    led = DagLedger(replay_window=64, max_skew_s=1e9, orphan_cap=64); led.register(a)
    base = Tx.create(a, [DagLedger.GENESIS], "telemetry", {"v": 1}, 1.0, seq=1)

    def fn(b: bytes):
        # decode a JSON description of a transaction (the shape a network layer would hand over) into a Tx and add it
        try:
            d = json.loads(b)
            tx = Tx(str(d["id"]), str(d["i"]), tuple(str(x) for x in d["p"]), str(d["k"]), d["d"] if isinstance(d["d"], dict) else {}, float(d["t"]), bytes.fromhex(d["s"]), int(d.get("q", 0)))
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            return None
        try:
            led.add(tx, now=1.0)
        except LedgerError:
            pass
        return None
    seed = json.dumps({"id": base.tx_id, "i": "a", "p": list(base.parents), "k": "telemetry", "d": {"v": 1}, "t": 1.0, "s": base.sig.hex(), "q": 1}).encode()
    return Target("dag_ledger_add", fn, [seed], (), _json_fixup)


def t_snapshot() -> Target:
    from gridos.l2_mesh.dag import Snapshot
    com = [Identity("c1"), Identity("c2")]
    pubs = {c.name: c.public for c in com}
    led = DagLedger(); led.register(Identity("a"))
    snap = led.make_snapshot(com)

    def fn(b: bytes):
        try:
            d = json.loads(b)
            s = Snapshot(int(d["e"]), float(d["c"]), int(d["n"]), str(d["r"]), [(str(x[0]), float(x[1])) for x in d["f"]], dict(d["s"]), dict(d["k"]), list(d["q"]), [(str(n), bytes.fromhex(g)) for n, g in d["g"]])
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            return None
        try:
            DagLedger.from_snapshot(s, pubs, 2, replay_window=16)
        except (LedgerError, ValueError):
            pass
        return None
    seed = json.dumps({"e": 1, "c": 1.0, "n": 0, "r": snap.pruned_root, "f": [], "s": {}, "k": snap.keys and {k: v for k, v in snap.keys.items()}, "q": [], "g": [[n, g.hex()] for n, g in snap.signatures]}).encode()
    return Target("snapshot_bootstrap", fn, [seed], (), _json_fixup)


def t_scenario() -> Target:
    from pydantic import ValidationError
    from gridos.api.scenario_builder import TEMPLATE, ScenarioSpec

    def fn(b: bytes):
        try:
            d = json.loads(b)
        except ValueError:
            return None
        ScenarioSpec.model_validate(d)
        return None
    return Target("scenario_spec", fn, [json.dumps(TEMPLATE).encode()], (ValidationError,), _json_fixup, 8192)


ALL = {"hdlc": t_hdlc, "cosim": t_cosim, "goose": t_goose, "dlms_parse": t_dlms_parse, "dlms_server": t_dlms_server, "sep2": t_sep2, "batch": t_batch, "pki": t_pki, "x509": t_x509,
       "ledger": t_ledger, "snapshot": t_snapshot, "scenario": t_scenario}
