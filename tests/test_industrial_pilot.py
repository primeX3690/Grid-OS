import asyncio
from datetime import datetime, timedelta, timezone
from io import StringIO
from struct import pack
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from gridos.adapters.live import LiveFieldAdapter
from gridos.backtest import ProjectCosts, report_html, run_backtest, sample_csv
from gridos.config import SHADOW_BANNER, load_config
from gridos.l1_twin.abt_genco import Generator, ScheduleBlock, analyze_schedule
from gridos.l1_twin.bacnet_client import BMS_DEMO_POINTS, _object_property, _read_request, _read_value
from gridos.l1_twin.interlock import OperationBlocked
from gridos.l1_twin.modbus_mfm import METER_MAPS, MeterMap, MeterRegister, MfmReplay, MfmRtuReader, _rtu_crc
from gridos.l1_twin.opcua_bridge import OpcuaBridge, OpcuaPoint
from gridos.l1_twin.pal import Command, CommandGate, PointMap, PointSpec, Quality, SimulatedImpact
from gridos.l5_intel.cerc_dsm import genco_block_payable
from gridos.l5_intel.live_demand import LiveDemandMonitor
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


def test_rtu_uses_unicast_reads_and_rejects_crc_failure():
    class Serial:
        def __init__(self):
            self.reply = b""
            self.frames = []
            self.bad_crc = False

        def reset_input_buffer(self):
            self.reply = b""

        def write(self, message):
            self.frames.append(message)
            reply = b"\x01\x04\x02" + pack(">H", 23)
            self.reply = reply + (_rtu_crc(reply) if not self.bad_crc else b"\x00\x00")
            return len(message)

        def read(self, size):
            head, self.reply = self.reply[:size], self.reply[size:]
            return head

        def close(self):
            pass

    serial = Serial()
    meter = MeterMap("Test", 4, (MeterRegister("active_kw", 22, "kW", "u16"),), "local")
    reader = MfmRtuReader(meter, "COM3", serial_factory=lambda **settings: serial)
    assert reader.poll()[0].value == 23
    payload = bytes((1, 4, 0, 22, 0, 1))
    assert serial.frames == [payload + _rtu_crc(payload)]
    serial.bad_crc = True
    assert reader.poll() == []
    assert "CRC" in reader.health()["last_error"]


def test_opcua_subscription_yields_timestamped_notification_and_deletes_items():
    stamp = datetime(2026, 12, 1, 8, tzinfo=timezone.utc)
    state = []

    class Subscription:
        def __init__(self, handler):
            self.handler = handler

        async def subscribe_data_change(self, nodes, queuesize, sampling_interval):
            value = SimpleNamespace(Value=SimpleNamespace(Value=4), StatusCode=None,
                                    SourceTimestamp=stamp, ServerTimestamp=None)
            data = SimpleNamespace(monitored_item=SimpleNamespace(Value=value))
            self.handler.datachange_notification(nodes[0], 4, data)
            assert queuesize == 1 and sampling_interval == 1000
            return [1]

        async def delete(self):
            state.append("deleted")

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            state.append("closed")

        def get_node(self, node_id):
            return SimpleNamespace(nodeid=node_id)

        async def create_subscription(self, period, handler):
            assert period == 1000
            return Subscription(handler)

    async def read():
        bridge = OpcuaBridge("opc.tcp://localhost:4840", [OpcuaPoint("pump.kw", "ns=2;i=1", 2)], client_factory=Client)
        async with bridge.subscribe() as updates:
            return await anext(updates)

    samples = asyncio.run(read())
    assert samples[0].value == 8 and samples[0].ts == stamp.timestamp()
    assert state == ["deleted", "closed"]


def test_live_demand_integrates_kw_kva_and_resets_gap():
    guard = LiveDemandMonitor(500, excess_inr_per_kva=600, flexible_loads=(FlexibleLoad("Chiller-2", 250),))
    for i in range(901):
        kva = 390 + i / 7
        result = guard.observe(i, kva * 0.9, kva)
    assert result["demand_kva"] == pytest.approx(390 + 449.5 / 7)
    assert result["demand_kw"] == pytest.approx(result["demand_kva"] * 0.9)
    assert result["alert"]["lead_minutes"] is not None
    assert result["alert"]["suggested_loads"] == ["Chiller-2"]
    assert result["alert"]["estimated_penalty_avoided_inr"] > 0
    assert guard.observe(910, 450, 500)["window_seconds"] == 0


def test_sample_report_roi_and_downloadable_pdf():
    result = run_backtest(sample_csv("factory"), demo_tariff("MSEDCL"),
                          project_costs=ProjectCosts(200_000, 5000))
    assert result["annual_basis"] == "annualized from 1 complete billing month(s)"
    assert result["annual_savings_inr"] == pytest.approx(12 * result["savings_inr"])
    assert result["investment"]["first_year_roi_pct"] > 0
    from gridos.api.app import app
    response = TestClient(app).post("/api/v4/factory/backtest?format=pdf", json={"sample": "data_center"})
    assert response.status_code == 200 and response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF-1.4")
    assert b"Before-vs-After Savings Report" in response.content
    position = int(response.content.split(b"startxref\n")[1].splitlines()[0])
    assert response.content[position:].startswith(b"xref")


def test_replay_pilot_and_renewable_edition_isolation(monkeypatch):
    from fastapi import FastAPI
    from gridos.api.app import pilot_lifespan
    from gridos.api import edition_api
    from gridos.api.license_gate import install

    monkeypatch.setenv("GRIDOS_PILOT_CONFIG", "configs/pilots/factory-replay.json")
    trial = FastAPI(lifespan=pilot_lifespan)
    trial.include_router(edition_api.router)
    install(trial, LicenseManager(mode="sandbox"), "FACTORY_CAMPUS")
    with TestClient(trial) as scoped:
        response = scoped.get("/api/v4/factory/demand/live").json()
        assert response["sources"][0]["replay"] and response["sources"][0]["demand"]["window_seconds"] >= 899
        assert scoped.get("/api/v4/bacnet/live").status_code == 403

    trial = FastAPI()
    trial.include_router(edition_api.router)
    install(trial, LicenseManager(mode="sandbox"), "SOLAR_WIND_IPP")
    with TestClient(trial) as scoped:
        model = scoped.post("/api/v4/renewables/ramp", json={
            "capacity_mw": 60, "ramp_limit_mw_min": 0.2, "measured_mw": [30, 35, 42],
        })
        assert model.status_code == 200 and model.json()["blocks"][0]["exceeds_limit"]
        assert scoped.post("/api/v4/factory/backtest", json={"sample": "factory"}).status_code == 403
        assert scoped.get("/api/v4/genco/ramp").status_code == 403


def test_ride_through_capture_distinguishes_resolved_and_truncated_dips():
    from gridos.datacenter.availability import voltage_dips
    resolved, truncated = voltage_dips([1, 0.5, 0.6, 1, 0.7], 2.0)
    assert resolved["duration_ms"] == 4 and resolved["resolved_below_10ms"]
    assert not truncated["complete"] and not truncated["resolved_below_10ms"]
