import pytest
from gridos.l1_twin.hil_udp import HILPlantServer, HILTimeout, UdpHILTransport, pack, unpack
from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.l5_intel.sandbox import RegulatorySandbox, compare_codes, live_switch
from gridos.sim.scenarios import build_demo_area


def test_codes_produce_different_verdicts_for_same_incident():
    rows = {r["code"]: r for r in compare_codes(duration_s=25)}
    assert len(rows) == 5 and rows["NP-NEA"]["compliant"] and not rows["EU-SOGL"]["compliant"]
    assert rows["SA-60HZ"]["f_nom"] == 60.0 and rows["SA-60HZ"]["nadir_hz"] > 58
    assert all(not r["verified_code"] for r in rows.values())


def test_live_switch_retunes_running_agent():
    r = live_switch()
    assert [c for _, c in r["history"]] == ["NP-NEA", "EU-SOGL"] and r["deadband_after_hz"] < 0.02


def test_sandbox_rejects_wrong_frequency_code():
    a = build_demo_area(); sb = RegulatorySandbox(a, EdgeAgent(a))
    with pytest.raises(ValueError):
        sb.apply("SA-60HZ")


def test_frame_roundtrip_and_validation():
    seq, vals = unpack(pack(7, [1.0, 2.5]))
    assert seq == 7 and vals == [1.0, 2.5]
    with pytest.raises(ValueError):
        unpack(b"XXXX" + pack(1, [1.0])[4:])


def test_udp_hil_closed_loop_and_watchdog():
    a = build_demo_area()
    sp, ms = ["bat:bess-1"], ["f_hz", "rocof", "load_mw", "gen_mw", "soc:bess-1"]
    srv = HILPlantServer(a, sp, ms); srv.start()
    cli = UdpHILTransport("127.0.0.1", srv.port, sp, ms, timeout_s=0.1, retries=1, operation_mode="CLOSED_LOOP")
    try:
        fr = cli.exchange({"bat:bess-1": 5.0})
        assert fr.measurements["f_hz"] > 40 and a.batteries[0].p == 5.0
        fr2 = cli.exchange({})                          # NaN -> unchanged
        assert a.batteries[0].p == 5.0 and fr2.t > fr.t
        srv.drop_next = 2          # exactly the number of tries (retries+1)
        with pytest.raises(HILTimeout):
            cli.exchange({})
        assert cli.watchdog_trips == 1
        assert cli.exchange({}).t > fr2.t              # link recovers
    finally:
        cli.close(); srv.stop()
