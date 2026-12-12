"""Licence-scoped v4 endpoints exposing the grid-loss engines. The licence gate (middleware) decides access by path prefix, see
``licensing.editions.ROUTE_MODULES``; nothing in here checks the licence itself, so a route can never be exposed ungated by mistake
(test_phase4_licensing.py walks every route and asserts it maps to a module)."""
from __future__ import annotations

import csv
from io import StringIO
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..l1_twin import dlr_realtime as R
from ..l1_twin import transformer_c5791 as T
from ..l4_ai import bess_h2_cooptimizer as CO
from ..l4_ai import vvo_cvr as V
from ..l5_intel import dtr_audit as DA
from ..l5_intel import atc_loss

router = APIRouter()
MAX_N = 20_000


class WeatherIn(BaseModel):
    ta_c: float = Field(ge=-60, le=70)
    wind_ms: float = Field(ge=0, le=80)
    wind_from_deg: float = 0.0
    sun_wm2: float = Field(0.0, ge=0, le=1500)
    quality: float = Field(1.0, ge=0, le=1)
    dist_km: float = Field(0.0, ge=0)


class DlrIn(BaseModel):
    name: str = "span"
    azimuth_deg: float = 0.0
    current_a: float = Field(ge=0, le=20000)
    weather: list[WeatherIn] = Field(max_length=50)
    method: str = "ieee738"
    sag_ref_m: float = Field(6.0, gt=0, le=60)
    attach_h_m: float = Field(30.0, gt=0, le=200)
    min_clearance_m: float = Field(7.0, ge=0, le=50)


@router.post("/api/v4/dlr/rate")
def dlr_rate(b: DlrIn):
    if b.method not in ("ieee738", "cigre"):
        raise HTTPException(422, "method must be ieee738 or cigre")
    sp = R.Span(b.name, b.azimuth_deg, attach_h_m=b.attach_h_m, sag_ref_m=b.sag_ref_m, min_clearance_m=b.min_clearance_m)
    r = R.rate_span(sp, [R.Weather(**w.model_dump()) for w in b.weather], b.current_a, b.method)
    return r.__dict__


class AtcIn(BaseModel):
    dtr_kwh: list[float] = Field(max_length=MAX_N)
    consumer_kwh: list[list[float]] = Field(max_length=MAX_N)
    dt_h: float = Field(0.25, gt=0, le=24)
    r_lt_ohm: float = Field(0.02, gt=0)
    revenue_billed_inr: float | None = Field(None, ge=0)
    revenue_collected_inr: float | None = Field(None, ge=0)


class DtrCsv(BaseModel):
    csv: str = Field(min_length=1, max_length=2_000_000)
    dt_h: float = Field(0.25, gt=0, le=24)
    r_lt_ohm: float = Field(0.02, gt=0)


@router.post("/api/v4/atc/audit-csv")
def atc_audit_csv(body: DtrCsv):
    try:
        reader = csv.DictReader(StringIO(body.csv.removeprefix("\ufeff")))
        names = reader.fieldnames or ()
        consumers = [key for key in names if key.startswith("consumer_") and key.endswith("_kwh")]
        if "dtr_kwh" not in names or not consumers or len(consumers) > 256 or len(names) != len(set(names)):
            raise ValueError("CSV requires dtr_kwh and unique consumer_<id>_kwh columns (maximum 256)")
        dtr, readings = [], []
        for index, row in enumerate(reader, 1):
            if index > MAX_N:
                raise ValueError("too many DTR readings")
            dtr.append(float(row["dtr_kwh"]))
            readings.append([float(row[key]) for key in consumers])
        if not np.isfinite(dtr).all() or not np.isfinite(readings).all() or any(v < 0 for v in dtr) or np.any(np.asarray(readings) < 0):
            raise ValueError("energy readings must be finite and nonnegative")
        return {**atc_audit(AtcIn(dtr_kwh=dtr, consumer_kwh=readings, dt_h=body.dt_h, r_lt_ohm=body.r_lt_ohm)),
                "consumer_columns": consumers}
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/api/v4/atc/audit")
def atc_audit(b: AtcIn):
    if (b.revenue_billed_inr is None) != (b.revenue_collected_inr is None):
        raise HTTPException(422, "supply both billed and collected revenue for AT&C accounting")
    C = np.asarray(b.consumer_kwh, float)
    if C.ndim != 2 or C.shape[0] != len(b.dtr_kwh) or C.shape[0] < 4:
        raise HTTPException(422, "consumer_kwh must be (T, N) with T == len(dtr_kwh) >= 4")
    spec = DA.DtrSpec("api", r_lt_ohm=b.r_lt_ohm)
    a = DA.audit(np.asarray(b.dtr_kwh, float), C, spec, b.dt_h)
    top = DA.pinpoint(a["residual_kwh"], C) if a["flagged"] else []
    a["residual_kwh"] = [round(float(x), 4) for x in a["residual_kwh"][:500]]
    result = {**a, "suspects": top}
    if b.revenue_billed_inr is not None and b.revenue_collected_inr is not None:
        result["atc"] = atc_loss.atc(sum(b.dtr_kwh), float(C.sum()), b.revenue_billed_inr, b.revenue_collected_inr)
    return result


class DtrHealthIn(BaseModel):
    load_pu: list[float] = Field(max_length=MAX_N)
    ambient_c: list[float] = Field(max_length=MAX_N)
    dt_h: float = Field(0.25, gt=0, le=24)
    ch4_ppm: float = Field(0, ge=0)
    c2h4_ppm: float = Field(0, ge=0)
    c2h2_ppm: float = Field(0, ge=0)
    loss_of_life_h: float = Field(0, ge=0)


@router.post("/api/v4/dtr/health")
def dtr_health(b: DtrHealthIn):
    if len(b.load_pu) != len(b.ambient_c) or not b.load_pu:
        raise HTTPException(422, "load_pu and ambient_c must be equal-length and non-empty")
    p = T.C5791()
    sim = T.simulate(p, b.load_pu, b.ambient_c, b.dt_h)
    fault = T.duval_zone(b.ch4_ppm, b.c2h4_ppm, b.c2h2_ppm) if (b.ch4_ppm + b.c2h4_ppm + b.c2h2_ppm) > 0 else None
    rul = T.remaining_useful_life(p, b.loss_of_life_h + sim["state"].loss_of_life_h, sim["peak_hs_c"], fault)
    return {"peak_hot_spot_c": sim["peak_hs_c"], "loss_of_life_pct": sim["loss_of_life_pct"], "max_safe_load_pu_at_peak_ambient": T.max_loading(p, max(b.ambient_c)), **rul}


class VvoIn(BaseModel):
    nodes: int = Field(14, ge=3, le=200)
    loading: float = Field(0.5, gt=0, le=2)
    seed: int = 0


@router.post("/api/v4/vvo/optimise")
def vvo(b: VvoIn):
    o = V.optimise(V.demo_feeder(b.nodes, b.seed, heavy=b.loading))
    pick = lambda r: {k: r[k] for k in ("vmin", "vmax", "head_mw", "loss_mw")}
    return {"tap": o["tap"], "bank_steps": list(o["bank_steps"]), "feasible": o["feasible"], "baseline": pick(o["baseline"]), "optimised": pick(o["optimised"]),
            "demand_reduction_pct": o["demand_reduction_pct"], "loss_reduction_pct": o["loss_reduction_pct"]}


class CurtIn(BaseModel):
    scenarios_mw: list[list[float]] = Field(min_length=1, max_length=5)
    price: list[float]
    export_cap_mw: list[float]
    dt_h: float = Field(0.25, gt=0, le=1)
    over_pen: float = Field(2000.0, ge=0)
    under_pen: float = Field(2000.0, ge=0)


@router.post("/api/v4/curtailment/cooptimise")
def curtailment(b: CurtIn):
    S = np.asarray(b.scenarios_mw, float)
    T_ = S.shape[1] if S.ndim == 2 else 0
    if S.ndim != 2 or not 2 <= T_ <= 192 or len(b.price) != T_ or len(b.export_cap_mw) != T_:
        raise HTTPException(422, "scenarios_mw (S,T), price (T) and export_cap_mw (T) must agree; 2 <= T <= 192")
    w = (0.25, 0.5, 0.25) if S.shape[0] == 3 else tuple([1.0] * S.shape[0])
    try:
        r = CO.cooptimise(S, np.asarray(b.price), np.asarray(b.export_cap_mw), dt_h=b.dt_h, over_pen=b.over_pen, under_pen=b.under_pen, weights=w)
    except RuntimeError as e:
        raise HTTPException(422, str(e))
    return {"cost": r["cost"], "schedule_mw": r["schedule_mw"].tolist(), "expected_dev_mwh": r["expected_dev_mwh"],
            "expected_curtail_mwh": r["expected_curtail_mwh"], "h2_kg": r["h2_kg"]}
