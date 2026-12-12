"""Edition-scoped planning and replay endpoints. Field endpoints belong to the deployment."""
from __future__ import annotations

import base64
import csv
from dataclasses import asdict
from datetime import datetime
from decimal import DecimalException
from io import StringIO
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from gridos import backtest
from gridos.l5_intel.tariff_optimizer import Battery, FlexibleLoad, IndustrialTariff, MaxDemandGuard, demo_tariff

router = APIRouter()
Utility = Literal["UPPCL", "MSEDCL", "GUVNL", "BESCOM"]


class BacktestRequest(BaseModel):
    csv: str | None = Field(None, min_length=1, max_length=55_000_000)
    sample: Literal["factory", "data_center"] | None = None
    utility: Utility = "MSEDCL"
    contract_kva: float = Field(500, gt=0, le=1e7)
    tariff: dict | None = None
    battery: dict | None = None
    abt_csv: str | None = Field(None, max_length=2_000_000)
    generator: dict | None = None
    project_costs: dict | None = None


@router.post("/api/v4/factory/backtest")
def savings_report(body: BacktestRequest, format: Literal["json", "pdf"] = "json"):
    from gridos.l1_twin.abt_genco import Generator
    from gridos.reports.savings_pdf import report_pdf
    try:
        if (body.csv is None) == (body.sample is None):
            raise ValueError("provide a historical CSV or select one built-in sample")
        tariff = IndustrialTariff.from_mapping(body.tariff) if body.tariff else demo_tariff(body.utility, body.contract_kva)
        battery = Battery(**body.battery) if body.battery else None
        source = StringIO(body.csv.removeprefix("\ufeff")) if body.csv is not None else backtest.sample_csv(body.sample)
        abt = StringIO(body.abt_csv.removeprefix("\ufeff")) if body.abt_csv is not None else None
        generator = Generator(**body.generator) if body.generator is not None else None
        costs = backtest.ProjectCosts(**body.project_costs) if body.project_costs else None
        result = backtest.run_backtest(source, tariff, battery, flexible_loads=backtest.DEFAULT_LOADS,
                                       abt_source=abt, generator=generator, project_costs=costs)
        if body.sample:
            result["sample_profile"] = body.sample
        pdf = report_pdf(result)
        if format == "pdf":
            return Response(pdf, media_type="application/pdf",
                            headers={"Content-Disposition": 'attachment; filename="grid-os-savings-report.pdf"'})
        return {"summary": result, "html": backtest.report_html(result), "pdf_base64": base64.b64encode(pdf).decode("ascii")}
    except (ValueError, TypeError, KeyError, DecimalException) as exc:
        raise HTTPException(422, str(exc)) from exc


class DemandRequest(BaseModel):
    start_ist: datetime
    kva: list[float] = Field(min_length=1, max_length=180)
    contract_kva: float = Field(gt=0)
    sample_minutes: Literal[1, 15] = 1
    forecast_kva: list[float] | None = Field(default=None, max_length=15)
    flexible_loads: list[dict] | None = Field(default=None, max_length=40)


@router.post("/api/v4/factory/demand")
def demand_guard(body: DemandRequest):
    from datetime import timedelta
    try:
        loads = backtest.DEFAULT_LOADS if body.flexible_loads is None else tuple(FlexibleLoad(**v) for v in body.flexible_loads)
        guard = MaxDemandGuard(body.contract_kva, sample_minutes=body.sample_minutes, flexible_loads=loads)
        alert = None
        for i, kva in enumerate(body.kva):
            external = body.forecast_kva if i == len(body.kva) - 1 else None
            alert = guard.observe(body.start_ist + timedelta(minutes=i * body.sample_minutes), kva, external)
        return {"demand_kva": guard.demand_kva, "recommendation": asdict(alert) if alert else None}
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/api/v4/factory/tariff/{utility}")
def tariff_profile(utility: Utility):
    rate = demo_tariff(utility)
    return {"utility": rate.utility, "energy_basis": rate.energy_basis, "reference": rate.reference,
            "bands": [{"name": b.name, "hours_ist": b.hours, "inr_per_unit": float(b.rate)} for b in rate.bands]}


@router.get("/api/v4/factory/metering")
def meter_replay():
    from gridos.l1_twin.modbus_mfm import METER_MAPS, MfmReplay
    return {"source": "simulated", "opcua_bridge": "gridos.l1_twin.opcua_bridge.OpcuaBridge",
            "meters": [{"model": meter.model, "manual": meter.source,
                        "site_confirmation_required": meter.site_confirmation_required,
                        "samples": [asdict(s) for s in MfmReplay(meter).poll()]} for meter in METER_MAPS.values()]}


@router.get("/api/v4/bacnet/replay")
def bacnet_replay():
    from gridos.l1_twin.bacnet_client import replay_bms
    return {"source": "simulated", "samples": [asdict(s) for s in replay_bms()]}


def _live(request: Request, module: str, *, demand: bool = False):
    access = getattr(request.app.state, "edition_access", None)
    if access is not None and not access.allows_module(module):
        return {"sources": []}
    sources = getattr(request.app.state, "pilot_sources", ())
    snapshots = [source.snapshot() for source in sources
                 if source.module == module and (not demand or source.monitor is not None)]
    if demand:
        for snapshot in snapshots:
            snapshot["samples"] = []
    return {"sources": snapshots}


@router.get("/api/v4/factory/metering/live")
def live_factory(request: Request):
    return _live(request, "mfm_opcua")


@router.get("/api/v4/factory/demand/live")
def live_demand(request: Request):
    return _live(request, "mfm_opcua", demand=True)


@router.get("/api/v4/bacnet/live")
def live_bacnet(request: Request):
    return _live(request, "bacnet_bms")


@router.get("/api/v4/sunspec/live")
def live_sunspec(request: Request):
    return _live(request, "sunspec")


@router.get("/api/v4/utility/protocols/live")
def live_utility(request: Request):
    return _live(request, "utility_protocols")


class RideThroughRequest(BaseModel):
    remaining_voltage_pu: float | None = Field(None, ge=0, le=1)
    duration_ms: float | None = Field(None, gt=0, le=60_000)
    source: Literal["double_conversion_ups", "line_interactive_ups", "static_transfer_switch",
                    "generator_start_and_load", "mechanical_ats"] = "double_conversion_ups"
    supported_load_kw: float = Field(500, gt=0, le=1e6)
    available_backup_kwh: float = Field(50, ge=0, le=1e7)
    voltage_trace_pu: list[float] | None = Field(None, min_length=2, max_length=20_000)
    sample_spacing_ms: float | None = Field(None, gt=0, le=1000)


@router.post("/api/v4/datacenter/ride-through")
def dc_ride_through(body: RideThroughRequest):
    from gridos.datacenter.availability import ride_through, voltage_dips
    dips = None
    source = "simulated"
    voltage, duration = body.remaining_voltage_pu, body.duration_ms
    if body.voltage_trace_pu is not None:
        if body.sample_spacing_ms is None:
            raise HTTPException(422, "sample_spacing_ms is required for a recorded voltage trace")
        try:
            dips = voltage_dips(body.voltage_trace_pu, body.sample_spacing_ms)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        source = "recorded voltage trace"
        if not dips:
            return {"source": source, "dips": [], "sample_spacing_ms": body.sample_spacing_ms}
        event = max(dips, key=lambda row: row["duration_ms"])
        voltage, duration = event["minimum_voltage_pu"], event["duration_ms"]
        if not event["complete"]:
            return {"source": source, "dips": dips, "sample_spacing_ms": body.sample_spacing_ms,
                    "ride_through": "capture does not include the entire longest dip"}
    elif voltage is None or duration is None:
        raise HTTPException(422, "provide a voltage and duration or a voltage trace with sample spacing")
    result = ride_through(voltage, duration / 1000, body.source)
    needed = body.supported_load_kw * duration / 3_600_000
    energy_ok = body.available_backup_kwh >= needed
    return {"source": source, "dips": dips, "sample_spacing_ms": body.sample_spacing_ms,
            "equipment": result["source"], "transfer_time_s": result["transfer_time_s"],
            "load_sees_disturbance_s": result["load_sees_disturbance_s"],
            "ok": result["ok"] and energy_ok, "modeled_sub_10ms_transfer": result["transfer_time_s"] < 0.010,
            "modeled_backup_energy_kwh": needed, "backup_energy_sufficient": energy_ok}


@router.get("/api/v4/dg-sync")
def dg_sync():
    from gridos.l1_twin.resync import resync
    result = resync()
    result.pop("trajectory")
    return {"source": "simulated", **result}


class CoolingRequest(BaseModel):
    cooling_mw_th: list[float] | None = Field(None, min_length=2, max_length=192)
    ambient_c: list[float] | None = Field(None, min_length=2, max_length=192)
    it_mw: list[float] | None = Field(None, min_length=2, max_length=192)
    csv: str | None = Field(None, max_length=100_000)


@router.post("/api/v4/cooling/pue")
def cooling_pue(body: CoolingRequest):
    from gridos.l4_ai.district_cooling import District, cop, schedule
    fields = ("cooling_mw_th", "ambient_c", "it_mw")
    if body.csv is not None:
        try:
            reader = csv.DictReader(StringIO(body.csv.removeprefix("\ufeff")))
            if not {"timestamp", *fields} <= set(reader.fieldnames or ()):
                raise ValueError("CSV requires timestamp, cooling_mw_th, ambient_c and it_mw")
            rows = list(reader)
            if not 2 <= len(rows) <= 192:
                raise ValueError("provide two to 192 cooling intervals")
            stamps = [backtest.local_time(datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))) for row in rows]
            hours = backtest._cadence(stamps) / 60
            cooling, ambient, it = (np.asarray([float(row[key]) for row in rows]) for key in fields)
        except (AttributeError, TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
    else:
        if any(getattr(body, field) is None for field in fields):
            raise HTTPException(422, "provide a cooling CSV or all three scenario arrays")
        cooling, ambient, it = (np.asarray(getattr(body, field), dtype=float) for field in fields)
        hours = 1.0
    if not (cooling.shape == ambient.shape == it.shape and np.isfinite((cooling, ambient, it)).all()
            and np.all(cooling >= 0) and np.any(cooling > 0) and np.all(it > 0)):
        raise HTTPException(422, "provide aligned finite arrays, nonnegative cooling demand and positive IT load")
    model = District()
    result = schedule(model, cooling, ambient, dt_h=hours)
    if not result["feasible"]:
        return result
    return {"source": "historical scenario" if body.csv is not None else "simulated",
            "baseline_pue": float(1 + (cooling / cop(model, ambient)).sum() / it.sum()),
            "optimized_pue": float(1 + result["electric_mw"].sum() / it.sum()),
            "baseline_cooling_peak_mw": result["no_storage_peak_mw"], "optimized_cooling_peak_mw": result["peak_mw"]}


class AbtRequest(BaseModel):
    csv: str = Field(min_length=1, max_length=2_000_000)
    generator: dict
    initial_mw: float | None = None


@router.post("/api/v4/dsm/abt")
def abt(body: AbtRequest, request: Request):
    from gridos.l1_twin.abt_genco import Generator, analyze_schedule, read_schedule
    from gridos.l5_intel.cerc_dsm import REGULATION_AS_OF, genco_block_payable
    try:
        generator = Generator(**body.generator)
        access = getattr(request.app.state, "edition_access", None)
        if access and not access.allows_generator_kind(generator.kind):
            raise HTTPException(403, "Generator type is outside the renewable edition")
        blocks = read_schedule(StringIO(body.csv.removeprefix("\ufeff")))
        result = analyze_schedule(blocks, generator, initial_mw=body.initial_mw, settle=genco_block_payable)
        comparable = all(r["baseline_payable_inr"] is not None and r["modeled_payable_inr"] is not None for r in result)
        return {"model_version": REGULATION_AS_OF, "blocks": result,
                "estimated_penalties_avoided_inr": round(sum(max(0, r["baseline_payable_inr"]) - max(0, r["modeled_payable_inr"])
                                                             for r in result), 2) if comparable else None}
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/api/v4/genco/ramp")
def genco_ramp():
    from gridos.l1_twin import ne39
    from gridos.l3_packets.uc import commit, initial_state, unit_types
    from gridos.l4_ai.renewable_coord import RampLimiter
    net = ne39.load()
    demand = np.array([0.90, 0.96, 1.0, 0.94])
    units = unit_types(net)
    initial_state(net, units, demand[0])
    committed = commit(net, demand, units, dt_h=0.25)
    smooth = RampLimiter(limit_mw_min=1).run(np.array([22, 34, 30, 10, 28]), dt_s=900)
    return {"source": "simulated", "commitment_status": committed.status,
            "thermal_hydro_unit_types": [u.kind for u in units],
            "commitment_mw": committed.p.tolist(), "solar_delivered_mw": smooth.delivered.tolist()}


@router.get("/api/v4/genco/bess")
def bess_arbitrage():
    from gridos.l4_ai.bess_h2_cooptimizer import cooptimise
    output = cooptimise(np.array([[15, 15, 15, 15, 15, 15]]), np.array([20, 10, 10, 60, 80, 50]),
                        np.full(6, 24.0), elz=None, weights=(1.0,))
    return {"source": "simulated", "dispatch_mw": output["schedule_mw"].tolist(), "modeled_cost": output["cost"]}


class RenewableForecast(BaseModel):
    measured_mw: list[float] = Field(min_length=3, max_length=96)
    capacity_mw: float = Field(gt=0, allow_inf_nan=False)
    ramp_limit_mw_min: float = Field(gt=0, allow_inf_nan=False)
    weather_forecast_mw: list[float] | None = Field(None, max_length=8, min_length=1)


@router.post("/api/v4/renewables/ramp")
def renewable_ramp(body: RenewableForecast):
    """Report upcoming 15-minute ramps from a recent trend or site weather-derived forecast."""
    power = np.asarray(body.measured_mw, dtype=float)
    future = np.asarray(body.weather_forecast_mw, dtype=float) if body.weather_forecast_mw is not None else None
    for series in (power,) if future is None else (power, future):
        if not np.isfinite(series).all() or np.any((series < 0) | (series > body.capacity_mw)):
            raise HTTPException(422, "Generation inputs must be between zero and available capacity")
    if future is None:
        trend = float(np.median(np.diff(power[-5:])))
        future = np.clip(power[-1] + trend * np.arange(1, 5), 0, body.capacity_mw)
    previous = float(power[-1])
    advised = []
    limit = body.ramp_limit_mw_min * 15
    for i, mw in enumerate(future, 1):
        ramp = float(mw - previous)
        advised.append({"lead_minutes": 15 * i, "forecast_mw": float(mw),
                        "ramp_mw_min": ramp / 15, "exceeds_limit": abs(ramp) > limit})
        previous = float(mw)
    method = "site weather-to-power forecast" if body.weather_forecast_mw is not None else "recent 15-minute trend"
    return {"method": method, "blocks": advised}


class TelemetryFrame(BaseModel):
    frame: str = Field(min_length=1, max_length=65_536)


@router.post("/api/v4/ev/telemetry")
def ocpp_telemetry(body: TelemetryFrame):
    from gridos.l1_twin.ocpp import parse
    try:
        frame = parse(body.frame)
        if frame[0] != 2 or frame[2] not in ("MeterValues", "StatusNotification", "TransactionEvent"):
            raise ValueError("supply an OCPP meter, status, or transaction telemetry CALL")
        return {"action": frame[2], "telemetry": frame[3]}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/api/v4/ieee2030-5/telemetry")
def ieee2030_5_telemetry(body: TelemetryFrame):
    from xml.etree import ElementTree
    from gridos.l1_twin.ieee2030_5 import decode, local
    try:
        if "<!" in body.frame:
            raise ValueError("supply a plain IEEE 2030.5 telemetry resource")
        elem = ElementTree.fromstring(body.frame)
        kind = local(elem.tag)
        if kind not in ("DERStatus", "MirrorMeterReading"):
            raise ValueError("supply DERStatus or MirrorMeterReading")
        return {"resource": kind, "telemetry": decode(elem, kind, strict=True)}
    except (ValueError, ElementTree.ParseError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/api/v4/genco/protocols")
@router.get("/api/v4/sunspec/telemetry")
def generation_protocols():
    from gridos.l1_twin.pmu import MemoryRegisterBank
    from gridos.l1_twin.sunspec import SunSpecInverter, build_image
    backend = MemoryRegisterBank()
    backend.r = build_image()
    inverter = SunSpecInverter(backend)
    return {"source": "simulated", "iec61850": "gridos.l1_twin.iec61850",
            "sunspec_identity": inverter.common(), "sunspec_connected": inverter.connected()}


@router.get("/api/v4/utility/protocols")
@router.get("/api/v4/dlms/telemetry")
def utility_protocols():
    from gridos.l1_twin import dlms, dnp3, iec61850
    return {"dlms_cosem": dlms.__name__, "dnp3": dnp3.__name__,
            "iec61850": iec61850.__name__,
            "mode": "telemetry integration", "source": "adapter catalogue"}
