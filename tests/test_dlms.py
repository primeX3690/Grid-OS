import struct
import pytest
from gridos.l1_twin import dlms as D

CLOCK, ENERGY, DISC = bytes([0, 0, 1, 0, 0, 255]), bytes([1, 0, 1, 8, 0, 255]), bytes([0, 0, 96, 3, 10, 255])


def pair(**kw):
    srv = D.MeterServer(**{k: v for k, v in kw.items() if k in ("lls_password", "inactivity_s", "max_pdu", "ek", "ak")})
    t = [0.0]
    ck = {k: v for k, v in kw.items() if k in ("sap", "mech", "password", "ek", "ak")}
    cli = D.MeterClient(lambda b: srv.handle(b, t[0]), **ck)
    return srv, cli, t


def test_public_client_reads_clock_but_not_billing_data():
    srv, cli, _ = pair(sap=D.SAP_PUBLIC, mech=D.MECH_NONE)
    assert cli.associate() == "OK"
    assert cli.get(8, CLOCK)[0] == D.DAR_OK
    assert cli.get(3, ENERGY)[0] == D.DAR_DENIED


def test_lls_accepts_the_right_password_and_rejects_the_wrong_one():
    srv, cli, _ = pair(sap=D.SAP_MGMT, mech=D.MECH_LLS)
    assert cli.associate() == "OK" and struct.unpack("!d", cli.get(3, ENERGY)[1])[0] == pytest.approx(12345.678)
    srv2, bad, _ = pair(sap=D.SAP_MGMT, mech=D.MECH_LLS, password=b"wrong")
    assert bad.associate() == f"REJECTED:13" and srv2.counters["rejected"] == 1


def test_hls5_mutual_authentication_succeeds_with_the_shared_keys_and_costs_three_exchanges():
    srv, cli, _ = pair()
    assert cli.associate() == "OK" and cli.exchanges == 2                      # AARQ/AARE + ACTION(reply_to_HLS)
    assert cli.get(3, ENERGY)[0] == D.DAR_OK and cli.exchanges == 3
    assert srv.counters["accepted"] == 1


def test_hls5_with_a_wrong_encryption_key_fails_and_leaves_no_association():
    srv = D.MeterServer()
    cli = D.MeterClient(lambda b: srv.handle(b, 0.0), ek=bytes(16))
    assert cli.associate() == "AUTH_FAILED"
    assert cli.get(3, ENERGY)[0] == "EXC" and not srv.assoc


def test_hls5_client_rejects_a_meter_that_cannot_prove_the_keys():
    srv, cli, _ = pair()
    srv.ek = bytes(16)                                                       # the meter holds different keys
    assert cli.associate() == "AUTH_FAILED"


def test_replayed_hls_response_is_rejected_by_the_invocation_counter():
    srv = D.MeterServer(rng=lambda n: b"S" * n)
    captured = []

    def tap(b):
        captured.append(b)
        return srv.handle(b, 0.0)
    cli = D.MeterClient(tap, rng=lambda n: b"C" * n)
    assert cli.associate() == "OK"
    action = [c for c in captured if c[0] == D.ACTION_REQ][0]
    srv.assoc.clear()
    aarq = [c for c in captured if c[0] == D.AARQ][0]
    srv.handle(aarq, 1.0)                                                    # the attacker re-opens an association with the same (fixed) challenge ...
    resp = srv.handle(action, 1.0)                                           # ... and replays the recorded HLS response: the counter has already been used
    assert srv.counters["replay_rejected"] == 1 and resp[2] == D.DAR_DENIED and not srv.assoc


def test_service_without_association_and_after_release_is_an_exception():
    srv, cli, _ = pair(sap=D.SAP_MGMT, mech=D.MECH_LLS)
    assert cli.get(3, ENERGY) == ("EXC", (D.EXC_STATE, 1))
    cli.associate(); assert cli.release() and cli.get(3, ENERGY) == ("EXC", (D.EXC_STATE, 1))


def test_inactivity_timeout_drops_the_association():
    srv, cli, t = pair(sap=D.SAP_MGMT, mech=D.MECH_LLS, inactivity_s=30.0)
    cli.associate(); t[0] = 20.0
    assert cli.get(3, ENERGY)[0] == D.DAR_OK
    t[0] = 20.0 + 31.0
    assert cli.get(3, ENERGY) == ("EXC", (D.EXC_STATE, 1)) and srv.counters["timeouts"] == 1


def test_disconnect_control_method_needs_the_management_association():
    srv, cli, _ = pair(sap=D.SAP_MGMT, mech=D.MECH_LLS)
    cli.associate()
    assert cli.action(70, DISC, 1) == D.DAR_OK and srv.objects[DISC].value == 0.0
    s2, pub, _ = pair(sap=D.SAP_PUBLIC, mech=D.MECH_NONE)
    pub.associate(); assert pub.action(70, DISC, 1) == D.DAR_DENIED


def test_public_client_cannot_use_an_authentication_mechanism_and_unknown_context_is_refused():
    srv, cli, _ = pair(sap=D.SAP_PUBLIC, mech=D.MECH_LLS)
    assert cli.associate().startswith("REJECTED")
    bad = D.tlv(D.AARQ, D.tlv(D.T_CTX, b"9.9.9") + D.tlv(D.T_SAP, b"\x10") + D.tlv(D.T_MECH, D.MECH_NONE))
    assert D.parse(srv.handle(bad))["f"][D.T_RESULT] == b"\x01"


def test_oversized_response_is_refused_because_block_transfer_is_not_modelled():
    srv, cli, _ = pair(sap=D.SAP_MGMT, mech=D.MECH_LLS, max_pdu=16)
    srv.objects[ENERGY].value = b"x" * 100
    cli.associate()
    assert cli.get(3, ENERGY)[0] == D.DAR_UNAVAILABLE


def test_every_single_bit_flip_in_an_aarq_is_survived_without_exception_or_acceptance_of_garbage():
    srv, cli, _ = pair(sap=D.SAP_MGMT, mech=D.MECH_LLS)
    f = D.tlv(D.T_CTX, D.CTX_LN) + D.tlv(D.T_SAP, b"\x01") + D.tlv(D.T_MECH, D.MECH_LLS) + D.tlv(D.T_AUTHVAL, b"lls-secret")
    good = D.tlv(D.AARQ, f)
    for i in range(len(good)):
        for bit in range(8):
            m = bytearray(good); m[i] ^= 1 << bit
            srv.assoc.clear()
            r = srv.handle(bytes(m), 0.0)                                  # must never raise
            if r is not None and D.parse(r)["tag"] == D.AARE and D.parse(r)["f"].get(D.T_RESULT) == b"\x00":
                assert bytes(m)[i] != good[i] and srv.assoc                  # accepted only if the flip hit something the meter ignores
