import xml.etree.ElementTree as ET
from urllib import request as urlreq
from urllib.error import HTTPError

import pytest
from gridos.l1_twin.ieee2030_5 import ACTIVE, CANCELLED, NS, SCHEDULED, SUPERSEDED, DerAdapter, DerControl, Sep2Client, Sep2Server


@pytest.fixture
def env():
    clk = [1000]
    srv = Sep2Server(clock=lambda: clk[0]).start()
    cli = Sep2Client(srv.base)
    yield srv, cli, clk
    srv.stop()


def test_discovery_chain_and_namespaces(env):
    srv, cli, _ = env
    dcap = cli.get_xml("/dcap")
    assert dcap.tag == f"{{{NS}}}DeviceCapability"
    links = {c.tag.split("}")[1]: c.get("href") for c in dcap}
    assert links["EndDeviceListLink"] == "/edev" and links["DERProgramListLink"] == "/derp"
    assert cli.get_xml("/edev/0/der").find(f"{{{NS}}}DER") is not None
    assert cli.get_xml("/derp").find(f"{{{NS}}}DERProgram").findtext(f"{{{NS}}}primacy") == "89"
    assert int(cli.get_xml("/tm").findtext(f"{{{NS}}}currentTime")) == 1000


def test_control_lifecycle_scheduled_active_expired_cancelled(env):
    srv, cli, clk = env
    srv.add_control(DerControl("C1", start=1100, duration_s=300, fixed_w_pct100=-5000))
    assert cli.controls()[0]["status"] == SCHEDULED and cli.active_control() is None
    clk[0] = 1150
    ctl = cli.active_control()
    assert ctl["mrid"] == "C1" and ctl["fixed_w"] == -5000
    clk[0] = 1500
    assert cli.active_control() is None                                   # interval over
    clk[0] = 1200
    assert srv.cancel("C1") and cli.controls()[0]["status"] == CANCELLED and cli.active_control() is None


def test_primacy_and_recency_decide_which_overlapping_control_is_active(env):
    srv, cli, clk = env
    srv.add_control(DerControl("LOW", 1000, 600, primacy=90, fixed_w_pct100=1000, creation=1))
    srv.add_control(DerControl("HIGH", 1000, 600, primacy=10, fixed_w_pct100=-9000, creation=2))
    st = {c["mrid"]: c["status"] for c in cli.controls()}
    assert st == {"LOW": SUPERSEDED, "HIGH": ACTIVE} and cli.active_control()["mrid"] == "HIGH"
    srv.add_control(DerControl("HIGH2", 1000, 600, primacy=10, fixed_w_pct100=2000, creation=5))      # same primacy, newer wins
    assert cli.active_control()["mrid"] == "HIGH2"


def test_adapter_maps_percent_target_limit_and_disconnect_to_mw(env):
    srv, cli, clk = env
    ad = DerAdapter(set_max_w_mw=40.0)
    srv.add_control(DerControl("A", 1000, 100, fixed_w_pct100=-5000))
    assert ad.setpoint_mw(cli.active_control()) == pytest.approx(-20.0)
    srv.cancel("A"); srv.add_control(DerControl("B", 1000, 100, target_w=(6, 12), creation=9))
    assert ad.setpoint_mw(cli.active_control()) == pytest.approx(12.0)
    srv.cancel("B"); srv.add_control(DerControl("C", 1000, 100, fixed_w_pct100=10000, max_lim_w_pct100=2500, creation=10))
    assert ad.setpoint_mw(cli.active_control()) == pytest.approx(10.0)                                  # discharge 100 % limited to 25 %
    srv.cancel("C"); srv.add_control(DerControl("D", 1000, 100, op_mod_connect=False, creation=11))
    assert ad.setpoint_mw(cli.active_control()) == 0.0 and ad.connected is False
    assert ad.setpoint_mw(None, default=3.0) == 3.0


def test_status_settings_and_metering_upload(env):
    srv, cli, clk = env
    assert cli.put_status(soc_pct=72.5) == 204 and srv.der_status["stateOfChargeStatus"] == 7250
    assert cli.put_settings(40_000_000) == 204 and srv.der_settings["setMaxW"] == 40_000_000
    loc = cli.post_mup("MUP-1"); assert loc == "/mup/0"
    assert cli.post_reading(loc, 1234, 1001) == 204 and srv.readings["MUP-1"] == [(1001, 1234)]
    assert cli.get_xml("/edev/0/der/0/ders").find(f"{{{NS}}}stateOfChargeStatus") is not None


def test_bad_requests_are_refused_not_crashed(env):
    srv, cli, _ = env
    for method, path, body, want in (("PUT", "/edev/0/der/0/ders", b"<not xml", 400), ("PUT", "/edev/0/der/0/ders", b"<x xmlns='urn:other'/>", 400),
                                     ("PUT", "/nowhere", b"<a/>", 404), ("POST", "/mup", b"garbage", 400), ("GET", "/nope", None, 404),
                                     ("POST", "/mup/9", b'<MirrorMeterReading xmlns="urn:ieee:std:2030.5:ns"/>', 404),
                                     ("PUT", "/edev/0/der/0/ders", b'<DERStatus xmlns="urn:ieee:std:2030.5:ns"><stateOfChargeStatus><value>abc</value></stateOfChargeStatus></DERStatus>', 400)):
        assert cli._req(method, path, body)[0] == want
    assert cli.get_xml("/dcap") is not None                                                              # still alive


def test_control_xml_has_the_required_structure(env):
    srv, cli, _ = env
    srv.add_control(DerControl("X", 1000, 60, op_mod_energize=True, fixed_w_pct100=-100, max_lim_w_pct100=10000, target_w=(0, 5)))
    c = cli.get_xml("/derp/0/derc").find(f"{{{NS}}}DERControl")
    for tag in ("mRID", "creationTime", "EventStatus", "interval", "DERControlBase", "primacy"):
        assert c.find(f"{{{NS}}}{tag}") is not None
    base = c.find(f"{{{NS}}}DERControlBase")
    assert {x.tag.split("}")[1] for x in base} == {"opModEnergize", "opModFixedW", "opModMaxLimW", "opModTargetW"}


# ================================================================================================= schema, registration, FSA, EXI negotiation
import zlib

from gridos.l1_twin import ieee2030_5 as S

LFDI = S.lfdi_from_cert(b"--- test DER gateway certificate (DER bytes) ---")
PIN = S.make_pin(11111)


def test_identity_helpers_follow_the_check_digit_rule():
    assert len(LFDI) == 40 and LFDI == LFDI.upper()
    sfdi = S.sfdi_from_lfdi(LFDI)
    assert sfdi // 10 == int(LFDI[:9], 16) and S.check_digit_ok(sfdi) and len(str(sfdi)) <= 12
    assert S.make_pin(11111) == 111115 and S.check_digit_ok(PIN) and not S.check_digit_ok(PIN + 1)
    with pytest.raises(ValueError):
        S.sfdi_from_lfdi("XYZ")


def test_every_served_document_validates_against_the_schema_in_order(env):
    srv, cli, _ = env
    srv.add_control(DerControl("C1", 1000, 60, fixed_w_pct100=-2500, ramp_tms=500))
    cli.put_status(50.0, reading_time=1000); cli.put_settings(5_000_000, updated=1000); cli.put_availability(4_000_000, reading_time=1000)
    cli.put_capability(5_000_000, 10_000_000)
    for path, kind in (("/dcap", "DeviceCapability"), ("/tm", "Time"), ("/derp/0", "DERProgram"), ("/derp/0/dderc", "DefaultDERControl"),
                       ("/edev/0", "EndDevice"), ("/fsa/0", "FunctionSetAssignments"), ("/edev/0/der/0/ders", "DERStatus"),
                       ("/edev/0/der/0/derg", "DERSettings"), ("/edev/0/der/0/dera", "DERAvailability"), ("/edev/0/der/0/dercap", "DERCapability")):
        S.validate(cli.get_xml(path), kind)
    for c in cli.get_xml("/derp/0/derc").iter(f"{{{NS}}}DERControl"):
        S.validate(c, "DERControl")
    assert cli.get("/edev/0/der/0/derg")["setMaxW"] == {"multiplier": 3, "value": 5000}      # ActivePower: value fits Int16


def test_validator_refuses_order_type_range_and_missing_fields():
    good = S.encode("DERStatus", {"readingTime": 5, "stateOfChargeStatus": {"dateTime": 5, "value": 5000}})
    S.validate(good)
    cases = {
        "order": b'<DERStatus xmlns="urn:ieee:std:2030.5:ns"><stateOfChargeStatus><dateTime>1</dateTime><value>1</value></stateOfChargeStatus><readingTime>1</readingTime></DERStatus>',
        "missing": b'<DERStatus xmlns="urn:ieee:std:2030.5:ns"><stateOfChargeStatus><dateTime>1</dateTime><value>1</value></stateOfChargeStatus></DERStatus>',
        "range": b'<DERStatus xmlns="urn:ieee:std:2030.5:ns"><readingTime>1</readingTime><stateOfChargeStatus><dateTime>1</dateTime><value>10001</value></stateOfChargeStatus></DERStatus>',
        "unknown": b'<DERStatus xmlns="urn:ieee:std:2030.5:ns"><readingTime>1</readingTime><bogus>1</bogus></DERStatus>',
        "type": b'<DERStatus xmlns="urn:ieee:std:2030.5:ns"><readingTime>soon</readingTime></DERStatus>',
    }
    for name, body in cases.items():
        with pytest.raises(S.SchemaError):
            S.validate(ET.fromstring(body))
    ctl = S.encode("DERControl", DerControl("X", 1, 1, fixed_w_pct100=1).as_dict(0, set()))
    with pytest.raises(S.SchemaError):
        S.validate(ctl, strict=True)                                       # short mRID + primacy extension are GRID-OS profile only
    hex_mrid = "0123456789ABCDEF0123456789ABCDEF"
    S.validate(S.encode("DERControl", DerControl(hex_mrid, 1, 1, fixed_w_pct100=1).as_dict(0, set()), strict=True), strict=True)
    assert S.power(40e6) == {"multiplier": 4, "value": 4000} and S.watts(S.power(-12345678)) == pytest.approx(-12345678, rel=1e-4)


def test_end_device_registration_pin_and_function_set_assignments_end_to_end(env):
    srv, cli, clk = env
    fast = srv.add_program("PRG-FAST", 10, "frequency event program")
    fsa = srv.add_fsa("FSA-VPP", [0, fast], "VPP members")
    srv.provision(LFDI, PIN, fsa=[fsa])
    href = cli.register(LFDI, PIN, changed_time=999)
    assert href == "/edev/1" and srv.devices[1].lfdi == LFDI
    assert cli.register(LFDI, PIN, changed_time=1001) == "/edev/1"                       # re-registration: same resource
    reg = cli.get("/edev/1/rg", "Registration")
    assert reg == {"dateTimeRegistered": 1000, "pIN": PIN}
    srv.add_control(DerControl("BASE", 1000, 600, fixed_w_pct100=2000))                    # program 0, primacy 89
    srv.add_control(DerControl("EVT", 1000, 300, fixed_w_pct100=-8000, program=fast))       # primacy taken from its program (10)
    found = cli.discover()
    assert [p["mRID"] for p in found["programs"]] == ["PRG-FAST", "PRG0"]                  # ordered by primacy
    assert found["programs"][0]["controls"][0]["primacy"] == 10 and found["active"]["mrid"] == "EVT"
    assert cli.respond(found["active"], S.RSP_STARTED) == 201 and srv.responses[0]["status"] == S.RSP_STARTED
    assert srv.responses[0]["endDeviceLFDI"] == LFDI
    assert cli.put_status(80.0, reading_time=1000) == 204 and srv.devices[1].ders["stateOfChargeStatus"] == 8000
    assert srv.der_status == {}                                                           # the built-in device is untouched
    ad = DerAdapter(set_max_w_mw=10.0)
    assert ad.setpoint_mw(found["active"]) == pytest.approx(-8.0)
    clk[0] = 1400                                                                         # the event has ended -> base control again
    assert cli.discover()["active"]["mrid"] == "BASE"


def test_registration_is_refused_without_provisioning_or_with_a_wrong_pin(env):
    srv, cli, _ = env
    with pytest.raises(S.RegistrationError):
        cli.register(LFDI, PIN)                                                           # not provisioned -> 403
    other = S.lfdi_from_cert(b"another device")
    srv.provision(other, S.make_pin(22222))
    with pytest.raises(S.RegistrationError, match="PIN"):
        cli.register(other, PIN)                                                          # server shows a different PIN
    ed = S.encode("EndDevice", {"lFDI": other, "sFDI": S.sfdi_from_lfdi(LFDI), "changedTime": 1})
    assert cli._req("POST", "/edev", S.to_xml(ed))[0] == 400                               # sFDI not derived from the lFDI
    assert cli._req("POST", "/edev", b"<EndDevice xmlns='urn:ieee:std:2030.5:ns'><sFDI>12</sFDI></EndDevice>")[0] == 400
    with pytest.raises(ValueError):
        srv.provision(other, 123456)                                                      # PIN check digit wrong


class _StandInExi:
    """NOT EXI: a zlib stand-in that exercises the negotiation path (a real codec is plugged in the same way)."""

    def encode(self, xml: bytes) -> bytes:
        return zlib.compress(xml)

    def decode(self, data: bytes) -> bytes:
        return zlib.decompress(data)


def test_exi_media_type_is_negotiated_and_refused_without_a_codec(env):
    srv, cli, _ = env
    exi_cli = Sep2Client(srv.base, exi_codec=_StandInExi())
    rq = urlreq.Request(srv.base + "/dcap", headers={"Accept": S.MEDIA_EXI})
    with pytest.raises(HTTPError) as e:
        urlreq.urlopen(rq, timeout=5)
    assert e.value.code == 406                                                            # no codec on the server: refused, not guessed
    status = S.to_xml(S.encode("DERStatus", {"readingTime": 1}))
    assert exi_cli._req("PUT", "/edev/0/der/0/ders", status, exi=True)[0] == 415
    srv.exi_codec = _StandInExi()
    assert exi_cli.get_xml("/dcap", exi=True).tag == f"{{{NS}}}DeviceCapability"
    assert exi_cli._req("PUT", "/edev/0/der/0/ders", status, exi=True)[0] == 204 and srv.der_status["readingTime"] == 1
    assert exi_cli._req("PUT", "/edev/0/der/0/ders", b"not deflate", exi=False)[0] == 400


def test_strict_server_serves_the_published_shape():
    hex_mrid = "00112233445566778899AABBCCDDEEFF"
    srv = Sep2Server(clock=lambda: 1000, strict=True).start()
    try:
        srv.add_control(DerControl(hex_mrid, 900, 600, fixed_w_pct100=-1000))
        cli = Sep2Client(srv.base)
        c = cli.get_xml("/derp/0/derc").find(f"{{{NS}}}DERControl")
        S.validate(c, "DERControl", strict=True)
        assert c.find(f"{{{NS}}}primacy") is None
        assert cli.discover()["active"]["primacy"] == 89                                  # primacy comes from the DERProgram
    finally:
        srv.stop()


def test_hostile_bodies_never_crash_the_server(env):
    srv, cli, _ = env
    bodies = [b"", b"\x00\xff", b"<EndDevice xmlns='urn:ieee:std:2030.5:ns'><lFDI>AB</lFDI><sFDI>0</sFDI><changedTime>1</changedTime></EndDevice>",
              b"<Response xmlns='urn:ieee:std:2030.5:ns'><endDeviceLFDI>00</endDeviceLFDI><subject>nope</subject></Response>",
              b"<DERSettings xmlns='urn:ieee:std:2030.5:ns'><setGradW>1</setGradW><setMaxW><multiplier>200</multiplier><value>1</value></setMaxW>"
              b"<updatedTime>1</updatedTime></DERSettings>", b"<!DOCTYPE x [<!ENTITY a 'b'>]><x>&a;</x>"]
    for b in bodies:
        for path in ("/edev", "/rsp", "/mup", "/mup/0"):
            assert srv.post(path, b)[0] in (400, 403, 404)
        for path in ("/edev/0/der/0/ders", "/edev/0/der/0/derg", "/edev/7/der/0/ders"):
            assert srv.put(path, b)[0] in (400, 404)
    for path in ("/edev/x", "/edev/99/rg", "/derp/5/derc", "/fsa/9", "/edev/0/der/0/zz"):
        assert srv.get(path)[0] == 404
