"""Edition-scoped planning and replay endpoints. Field endpoints belong to the deployment."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from decimal import DecimalException
from io import StringIO
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from gridos import backtest
from gridos.l5_intel.tariff_optimizer import Battery, FlexibleLoad, IndustrialTariff, MaxDemandGuard, demo_tariff

router = APIRouter()
Utility = Literal["UPPCL", "MSEDCL", "GUVNL", "BESCOM"]


class BacktestRequest(BaseModel):
    csv: str = Field(min_length=1, max_length=10_000_000)
    utility: Utility = "MSEDCL"
    contract_kva: float = Field(500, gt=0, le=1e7)
    tariff: dict | None = None
    battery: dict | None = None
    abt_csv: str | None = Field(None, max_length=2_000_000)
    generator: dict | None = None


@router.post("/api/v4/factory/backtest")
def savings_report(body: BacktestRequest):
    from gridos.l1_twin.abt_genco import Generator
    try:
        tariff = IndustrialTariff.from_mapping(body.tariff) if body.tariff else demo_tariff(body.utility, body.contract_kva)
        battery = Battery(**body.battery) if body.battery else None
        source = StringIO(body.csv.removeprefix("\ufeff"))
        abt = StringIO(body.abt_csv.removeprefix("\ufeff")) if body.abt_csv is not None else None
        generator = Generator(**body.generator) if body.generator is not None else None
        result = backtest.run_backtest(source, tariff, battery, flexible_loads=backtest.DEFAULT_LOADS,
                                       abt_source=abt, generator=generator)
        return {"summary": result, "html": backtest.report_html(result)}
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


class RideThroughRequest(BaseModel):
    remaining_voltage_pu: float = Field(ge=0, le=1)
    duration_ms: float = Field(gt=0, le=60_000)
    source: Literal["double_conversion_ups", "line_interactive_ups", "static_transfer_switch",
                    "generator_start_and_load", "mechanical_ats"] = "double_conversion_ups"
    supported_load_kw: float = Field(500, gt=0, le=1e6)
    available_backup_kwh: float = Field(50, ge=0, le=1e7)


@router.post("/api/v4/datacenter/ride-through")
def dc_ride_through(body: RideThroughRequest):
    from gridos.datacenter.availability import ride_through
    result = ride_through(body.remaining_voltage_pu, body.duration_ms / 1000, body.source)
    needed = body.supported_load_kw * body.duration_ms / 3_600_000
    energy_ok = body.available_backup_kwh >= needed
    return {"source": "simulated", "equipment": result["source"], "transfer_time_s": result["transfer_time_s"],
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
    cooling_mw_th: list[float] = Field(min_length=2, max_length=96)
    ambient_c: list[float] = Field(min_length=2, max_length=96)
    it_mw: list[float] = Field(min_length=2, max_length=96)


@router.post("/api/v4/cooling/pue")
def cooling_pue(body: CoolingRequest):
    from gridos.l4_ai.district_cooling import District, cop, schedule
    cooling, ambient, it = (np.asarray(v, dtype=float) for v in (body.cooling_mw_th, body.ambient_c, body.it_mw))
    if not (cooling.shape == ambient.shape == it.shape and np.isfinite((cooling, ambient, it)).all()
            and np.all(cooling >= 0) and np.any(cooling > 0) and np.all(it > 0)):
        raise HTTPException(422, "provide aligned finite arrays, nonnegative cooling demand and positive IT load")
    model = District()
    result = schedule(model, cooling, ambient)
    if not result["feasible"]:
        return result
    return {"source": "simulated", "baseline_pue": float(1 + (cooling / cop(model, ambient)).sum() / it.sum()),
            "optimized_pue": float(1 + result["electric_mw"].sum() / it.sum()),
            "baseline_cooling_peak_mw": result["no_storage_peak_mw"], "optimized_cooling_peak_mw": result["peak_mw"]}


class AbtRequest(BaseModel):
    csv: str = Field(min_length=1, max_length=2_000_000)
    generator: dict
    initial_mw: float | None = None


@router.post("/api/v4/dsm/abt")
def abt(body: AbtRequest):
    from gridos.l1_twin.abt_genco import Generator, analyze_schedule, read_schedule
    from gridos.l5_intel.cerc_dsm import REGULATION_AS_OF, genco_block_payable
    try:
        blocks = read_schedule(StringIO(body.csv.removeprefix("\ufeff")))
        return {"model_version": REGULATION_AS_OF,
                "blocks": analyze_schedule(blocks, Generator(**body.generator), initial_mw=body.initial_mw,
                                           settle=genco_block_payable)}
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
    from gridos.l1_twin import dlms, dnp3
    return {"dlms_cosem": dlms.__name__, "dnp3": dnp3.__name__,
            "mode": "telemetry integration", "source": "adapter catalogue"}
