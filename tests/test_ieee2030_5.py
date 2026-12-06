import xml.etree.ElementTree as ET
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
