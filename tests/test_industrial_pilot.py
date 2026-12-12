import asyncio
from datetime import datetime, timedelta, timezone
from io import StringIO
from struct import pack
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from gridos.adapters.live import LiveFieldAdapter
from gridos.backtest import report_html, run_backtest
from gridos.config import SHADOW_BANNER, load_config
from gridos.l1_twin.abt_genco import Generator, ScheduleBlock, analyze_schedule
from gridos.l1_twin.bacnet_client import BMS_DEMO_POINTS, _object_property, _read_request, _read_value
from gridos.l1_twin.interlock import OperationBlocked
from gridos.l1_twin.modbus_mfm import METER_MAPS, MfmReplay
from gridos.l1_twin.opcua_bridge import OpcuaBridge, OpcuaPoint
from gridos.l1_twin.pal import Command, CommandGate, PointMap, PointSpec, Quality, SimulatedImpact
from gridos.l5_intel.cerc_dsm import genco_block_payable
from gridos.l5_intel.tariff_optimizer import Battery, FlexibleLoad, MaxDemandGuard, demo_tariff
from gridos.licensing import LicenseManager


@pytest.mark.parametrize("mode", ["SHADOW_READONLY", "ADVISORY"])
def test_live_adapter_blocks_direct_command_before_touching_transport(mode, caplog, monkeypatch):
    monkeypatch.setenv("GRIDOS_OPERATION_MODE", mode)
    pmap = PointMap([PointSpec("tap", "analog", writable=True)])
    adapter = LiveFieldAdapter(pmap, object(), [], operation_mode="CLOSED_LOOP")
    impact = SimulatedImpact(3, 5, 100, 0.3, 0.1)
    with pytest.raises(OperationBlocked) as exc:
        adapter.write(Command("tap", 1.0, 10, impact))
    event = exc.value.recommendation
    assert event.simulated_savings_inr == 115
    assert event.simulated_avoided_outages == pytest.approx(0.2)
    assert not adapter.connected and adapter.tid == 0
    assert caplog.records[-1].shadow_recommendation == event
    gate = CommandGate(pmap)
    with pytest.raises(OperationBlocked):
        gate.authorise("tap", 1, 10)
    assert gate.last == {}


def test_default_config_and_all_four_meter_replays():
    assert load_config(env={}).operation_mode == "SHADOW_READONLY"
    for meter in METER_MAPS.values():
        replay = MfmReplay(meter, start=0)
        samples = replay.poll()
        assert samples and all(s.quality == Quality.SUBSTITUTED for s in samples)
        assert replay.poll()[0].ts == 60


def test_bacnet_read_request_and_response_match_object_property_and_invoke():
    point = BMS_DEMO_POINTS[0]
    # A direct BACnet/IP analog-input Present_Value query and complex acknowledgement.
    request = _read_request(point, 3)
    assert request.hex() == "810a001101040003030c0c000000011955"
    payload = b"\x01\x00\x30\x03\x0c" + _object_property(point) + b"\x3e\x44" + pack(">f", 23.5) + b"\x3f"
    response = pack(">BBH", 0x81, 0x0A, len(payload) + 4) + payload
    assert _read_value(response, point, 3) == 23.5
    with pytest.raises(ValueError, match="unmatched"):
        _read_value(response, point, 4)


def test_opcua_bridge_preserves_source_timestamp_and_bad_quality():
    stamp = datetime(2026, 12, 1, 8, tzinfo=timezone.utc)

    class Client:
        def __init__(self, endpoint, timeout):
            self.calls = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        def get_node(self, node_id):
            async def read_data_value(*, raise_on_bad_status):
                assert raise_on_bad_status is False
                status = SimpleNamespace(is_good=lambda: node_id == "ns=2;i=1")
                return SimpleNamespace(Value=SimpleNamespace(Value=23.5), SourceTimestamp=stamp, ServerTimestamp=None,
                                       StatusCode=status)
            return SimpleNamespace(read_data_value=read_data_value)

    bridge = OpcuaBridge("opc.tcp://localhost:4840", [OpcuaPoint("pump.kw", "ns=2;i=1", 2),
                                                     OpcuaPoint("chiller.kw", "ns=2;i=2")], client_factory=Client)
    good, bad = asyncio.run(bridge.poll())
    assert good.value == 47 and good.ts == stamp.timestamp() and good.quality is Quality.GOOD
    assert bad.quality is Quality.INVALID


def test_demand_alert_uses_rolling_average_and_reports_available_actions():
    start = datetime(2026, 12, 1, 17, 0)
    guard = MaxDemandGuard(500, flexible_loads=(FlexibleLoad("Shift chiller", 65),))
    for i in range(14):
        assert guard.observe(start + timedelta(minutes=i), 460) is None
    alert = guard.observe(start + timedelta(minutes=14), 460, [510] * 15)
    assert guard.demand_kva == 460
    assert alert is not None and alert.lead_minutes == 13
    assert alert.suggested_loads == ("Shift chiller",) and alert.uncovered_kva == 0


def meter_csv(minutes=15):
    start = datetime(2026, 12, 1, 16)
    rows = ["timestamp,kw,pf,solar_kw,planned_solar_kw"]
    for i in range(240 // minutes):
        stamp = start + timedelta(minutes=minutes * i)
        load = 580 if stamp.hour == 18 else 280
        rows.append(f"{stamp.isoformat()},{load},0.9,10,0")
    return "\n".join(rows)


@pytest.mark.parametrize("minutes", [1, 15])
def test_csv_bess_replay_declares_coverage_and_saves_peak_demand(minutes):
    result = run_backtest(StringIO(meter_csv(minutes)), demo_tariff("MSEDCL"), Battery(220, 180))
    assert result["sample_minutes"] == minutes
    assert result["baseline"]["peak_kva"] == pytest.approx(570 / 0.9)
    assert result["peak_kva_shaved"] > 100
    assert result["savings_inr"] > 0 and result["md_penalties_avoided_inr"] > 0
    assert result["dsm_penalties_avoided_inr"] is None
    assert not result["complete_billing_months"]
    assert "Print / Save as PDF" in report_html(result)
    with pytest.raises(ValueError, match="gap"):
        run_backtest(StringIO("\n".join(meter_csv(minutes).splitlines()[:3] + meter_csv(minutes).splitlines()[4:])),
                     demo_tariff("MSEDCL"))


def test_dsm_reuses_seller_calculator_and_applies_plant_ramp():
    generator = Generator("THERMAL", 20, 100, 1, 1, "GENERAL_SELLER_2024_MODEL")
    stamp = datetime(2026, 12, 1, 8)
    blocks = [ScheduleBlock(stamp, 60, 80, 40, 50, 5)]
    modeled = analyze_schedule(blocks, generator, settle=genco_block_payable)[0]
    assert modeled["block_ist"] == 33 and modeled["advisory_mw"] == 55
    assert modeled["baseline_payable_inr"] > modeled["modeled_payable_inr"]
    replay = "timestamp,schedule_mw,available_mw,actual_mw,reference_rate_inr_kwh\n2026-12-01T08:00,60,80,40,5\n"
    result = run_backtest(StringIO(meter_csv()), demo_tariff("UPPCL"), abt_source=StringIO(replay), generator=generator)
    assert result["dsm_penalties_avoided_inr"] > 0


def test_factory_profile_filters_simulations_and_serves_one_click_report():
    from gridos.api.app import app
    from gridos.api.auth import EditionAccess
    from gridos.licensing import issue, keygen

    private, public = keygen()
    token = issue(private, "factory", "FACTORY_CAMPUS", 1)
    manager = LicenseManager(token, public, mode="enforced")
    # Exercise the same access object used by both dashboard metadata and API routing.
    from fastapi import FastAPI
    from gridos.api import edition_api
    from gridos.api.license_gate import install
    trial = FastAPI()
    trial.include_router(edition_api.router)
    install(trial, manager)
    scoped = TestClient(trial)
    assert scoped.get("/api/license").json()["modules"] == ["industrial_tariff", "md_guard", "mfm_opcua", "savings_report"]
    assert scoped.get("/api/v4/bacnet/replay").status_code == 403
    assert scoped.get("/traces/ops").status_code == 403
    assert scoped.post("/api/v2/scenario/run", json={}).status_code == 403
    assert not EditionAccess(manager, "DATACENTER_TIER4").describe()["modules"]
    report = scoped.post("/api/v4/factory/backtest", json={"csv": meter_csv(), "utility": "MSEDCL"})
    assert report.status_code == 200 and "Before-vs-After" in report.json()["html"]
    health = TestClient(app).get("/health")
    assert health.headers["X-GridOS-Operation-Banner"] == SHADOW_BANNER
    assert health.json()["hardware_interlock_verified"] is False
