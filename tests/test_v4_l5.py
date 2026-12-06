"""V4 layer 5: CIM-style registry, consent-based exchange, advisory-only forecasts."""
import dataclasses

import pytest

from gridos.l2_mesh.crypto import Identity
from gridos.l4_ai.tiers import Plan
from gridos.l5_intel.advisory import (Acknowledgement, AdvisoryOnly, ForecastAdvisory, acknowledge, dispatch, sign_advisory, to_planning_targets)
from gridos.l5_intel.cim import CimError, CimRegistry, MarketDocument, Participant, TimeSeries, eic_check_char, valid_eic
from gridos.l5_intel.consent import Consent, ConsentDenied, ConsentLedger

DE, FR, GB, AT, NL = "10YDE-VE-------2", "10YFR-RTE------C", "10YGB----------A", "10YAT-APG------L", "10YNL----------L"
PUBLISHED_EIC = ["10YDE-VE-------2", "10YFR-RTE------C", "10YGB----------A", "10YAT-APG------L", "10YNL----------L", "10YBE----------2", "10YCH-SWISSGRIDZ", "10Y1001A1001A83F",
                 "10YES-REE------0", "10YPL-AREA-----S", "10YIT-GRTN-----B"]


def _doc(mrid="DOC-1", rev=1, sender=DE, receiver=FR, n=4, q0=100.0):
    pts = tuple((i + 1, q0 + i) for i in range(n))
    ts1 = TimeSeries("TS1", "A01", DE, DE, "MAW", "PT15M", pts)
    ts2 = TimeSeries("TS2", "A01", FR, FR, "MAW", "PT15M", pts)
    return MarketDocument(mrid, rev, "A65", "2026-11-23T00:00Z", Participant(sender), Participant(receiver), "2026-11-24T00:00Z", f"2026-11-24T0{n // 4}:00Z", (ts1, ts2))


def _reg():
    reg, de = CimRegistry(), Identity("de")
    reg.register_participant(DE, de)
    return reg, de


# ---------------------------------------------------------------------------------------------------------------- EIC + documents
def test_eic_check_characters_match_published_codes():
    assert all(valid_eic(c) for c in PUBLISHED_EIC)
    assert not valid_eic("10YDE-VE-------3") and not valid_eic("10YDE-VE------2") and not valid_eic("10yde-ve-------2")
    assert eic_check_char("10YDE-VE-------") == "2"
    with pytest.raises(ValueError):
        eic_check_char("short")


def test_document_validation_catches_structural_errors():
    _doc().validate()
    bad = [dataclasses.replace(_doc(), sender=Participant("10YDE-VE-------9")),
           dataclasses.replace(_doc(), doc_type="ZZZ"),
           dataclasses.replace(_doc(), period_end="2026-11-23T00:00Z"),
           dataclasses.replace(_doc(), series=(dataclasses.replace(_doc().series[0], points=((1, 1.0), (3, 2.0), (4, 3.0), (5, 4.0))),)),
           dataclasses.replace(_doc(), series=(dataclasses.replace(_doc().series[0], points=((1, 1.0), (2, float("nan")), (3, 1.0), (4, 1.0))),)),
           dataclasses.replace(_doc(), series=(dataclasses.replace(_doc().series[0], unit="PARSEC"),)),
           dataclasses.replace(_doc(), series=())]
    for d in bad:
        with pytest.raises(CimError):
            d.validate()


def test_xml_roundtrip_and_rejection_of_broken_xml():
    d = _doc()
    assert MarketDocument.from_xml(d.to_xml()) == d
    for broken in ("<not-xml", d.to_xml().replace("revisionNumber", "revision"), d.to_xml().replace("<ns0:position>2</ns0:position>", "<ns0:position>9</ns0:position>")):
        with pytest.raises(CimError):
            MarketDocument.from_xml(broken)


def test_registry_signs_versions_and_detects_tampering():
    reg, de = _reg()
    reg.publish(_doc(), de)
    reg.publish(_doc(rev=2, q0=200.0), de)
    with pytest.raises(CimError, match="does not supersede"):
        reg.publish(_doc(rev=2), de)
    with pytest.raises(CimError, match="registered key"):
        reg.publish(_doc(mrid="DOC-2"), Identity("mallory"))
    assert reg.latest("DOC-1").doc.revision == 2
    assert [e.doc.revision for e in reg.query(doc_type="A65", domain=FR)] == [2]
    assert len(reg.query(latest_only=False)) == 2 and reg.query(domain=GB) == []
    assert reg.verify_chain()
    reg.entries[0].xml = reg.entries[0].xml.replace("100.0", "999.0")
    assert not reg.verify_chain()


# ---------------------------------------------------------------------------------------------------------------- consent
def _exchange():
    reg, de = _reg()
    fr = Identity("fr"); reg.register_participant(FR, fr)
    reg.publish(_doc(), de)
    led = ConsentLedger(reg)
    return reg, led, de, fr


def _consent(**kw):
    base = dict(id="C1", grantor=DE, grantee=FR, purposes=("congestion-forecast",), doc_types=("A65",), domains=(DE,), fields=("quantities", "period"), not_before=100.0, not_after=1000.0)
    base.update(kw)
    return Consent(**base)


def test_owner_reads_everything_others_need_consent():
    reg, led, de, fr = _exchange()
    full = led.fetch(DE, "DOC-1", "own-use", 500.0)
    assert full["sender"] == DE and len(full["series"]) == 2
    with pytest.raises(ConsentDenied, match="no valid consent"):
        led.fetch(FR, "DOC-1", "congestion-forecast", 500.0)
    with pytest.raises(ConsentDenied, match="no such document"):
        led.fetch(FR, "NOPE", "x", 500.0)


def test_consent_gives_a_projection_not_the_document():
    reg, led, de, fr = _exchange()
    led.grant(_consent(), de)
    r = led.fetch(FR, "DOC-1", "congestion-forecast", 500.0)
    assert "sender" not in r                                              # identity field was not consented
    assert [s["mRID"] for s in r["series"]] == ["TS1"]                   # only the series in the consented domain
    assert r["series"][0]["points"] == [[1, 100.0], [2, 101.0], [3, 102.0], [4, 103.0]]
    assert "in" not in r["series"][0] and "businessType" not in r["series"][0]
    assert r["period"] == ["2026-11-24T00:00Z", "2026-11-24T01:00Z"]


def test_wrong_purpose_type_time_grantee_and_revocation_are_denied():
    reg, led, de, fr = _exchange()
    led.grant(_consent(), de)
    for purpose, now, who in [("marketing", 500.0, FR), ("congestion-forecast", 50.0, FR), ("congestion-forecast", 2000.0, FR), ("congestion-forecast", 500.0, GB)]:
        with pytest.raises(ConsentDenied):
            led.fetch(who, "DOC-1", purpose, now)
    led.fetch(FR, "DOC-1", "congestion-forecast", 500.0)
    led.revoke("C1", de, 600.0)
    led.fetch(FR, "DOC-1", "congestion-forecast", 550.0)                  # before the revocation time it was valid
    with pytest.raises(ConsentDenied):
        led.fetch(FR, "DOC-1", "congestion-forecast", 601.0)


def test_only_the_data_owner_can_grant_and_forged_consents_do_not_work():
    reg, led, de, fr = _exchange()
    with pytest.raises(ConsentDenied, match="only the registered key"):
        led.grant(_consent(), fr)                                         # the grantee cannot grant itself access
    signed = led.grant(_consent(), de)
    led.consents["C1"] = dataclasses.replace(signed, fields=("identity", "quantities", "period", "domains", "business_type"), domains=("*",))   # widened after signing
    with pytest.raises(ConsentDenied):
        led.fetch(FR, "DOC-1", "congestion-forecast", 500.0)
    with pytest.raises(ConsentDenied, match="unknown fields"):
        led.grant(_consent(id="C2", fields=("passwords",)), de)


def test_every_decision_is_in_a_tamper_evident_audit_trail():
    reg, led, de, fr = _exchange()
    led.grant(_consent(), de)
    led.fetch(FR, "DOC-1", "congestion-forecast", 500.0)
    with pytest.raises(ConsentDenied):
        led.fetch(FR, "DOC-1", "marketing", 500.0)
    assert [a["e"]["result"] for a in led.audit] == ["allow", "deny:no-valid-consent"] and led.audit_ok()
    led.audit[0]["e"]["result"] = "deny"
    assert not led.audit_ok()


# ---------------------------------------------------------------------------------------------------------------- advisory only
def _advisory(l5):
    return sign_advisory(ForecastAdvisory("ADV-1", "RE_FORECAST", "North", 2.0, (180.0, 220.0, 900.0), "xgboost", 1000.0, 5000.0, "l5"), l5)


def test_an_advisory_cannot_be_dispatched_or_mutated():
    l5 = Identity("l5")
    adv = _advisory(l5)
    assert ForecastAdvisory.executable is False
    with pytest.raises(AdvisoryOnly, match="cannot be dispatched"):
        dispatch(adv)
    with pytest.raises(dataclasses.FrozenInstanceError):
        adv.values = (1.0,)                                               # type: ignore[misc]
    with pytest.raises(AdvisoryOnly, match="not acknowledged"):
        to_planning_targets(adv, None, l5.public, l5.public, 1500.0)


def test_acknowledged_advisory_yields_bounded_planning_targets_only():
    l5, op = Identity("l5"), Identity("operator")
    adv = _advisory(l5)
    ack = acknowledge(Acknowledgement("ADV-1", "operator", ("North",), 300.0, 4000.0), op)
    plan = to_planning_targets(adv, ack, l5.public, op.public, 1500.0)
    assert isinstance(plan, Plan) and plan.horizon_s == 7200.0
    assert plan.targets == {"North:h1": 180.0, "North:h2": 220.0, "North:h3": 300.0}      # 900 MW clamped to the acknowledgement's bound


@pytest.mark.parametrize("what", ["tampered", "wrong_area", "expired", "wrong_approver", "wrong_advisory"])
def test_acknowledgement_scope_expiry_and_signatures_are_enforced(what):
    l5, op, other = Identity("l5"), Identity("operator"), Identity("other")
    adv = _advisory(l5)
    ack = acknowledge(Acknowledgement("ADV-1", "operator", ("North",), 300.0, 4000.0), op)
    approver, now = op.public, 1500.0
    if what == "tampered":
        adv = dataclasses.replace(adv, values=(1.0, 2.0, 3.0))
    elif what == "wrong_area":
        ack = acknowledge(Acknowledgement("ADV-1", "operator", ("South",), 300.0, 4000.0), op)
    elif what == "expired":
        now = 4500.0
    elif what == "wrong_approver":
        approver = other.public
    elif what == "wrong_advisory":
        ack = acknowledge(Acknowledgement("ADV-9", "operator", ("North",), 300.0, 4000.0), op)
    with pytest.raises(AdvisoryOnly):
        to_planning_targets(adv, ack, l5.public, approver, now)
