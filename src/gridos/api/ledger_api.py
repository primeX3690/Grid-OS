"""Carbon-ledger API (Article 6.2 ITMO / corresponding-adjustment ledger) with reconciliation exports.

  GET  /api/v3/ledger/health                         (open)       chain and balance status
  GET  /api/v3/ledger/blocks | /balance | /btr/{year} | /emission-factors              (viewer+)
  GET  /api/v3/ledger/export/reconciliation.csv | .json | /audit | /verify             (viewer+)
  POST /api/v3/ledger/receipts                       (operator+)  delivered packet {packet_id, src, dst, mwh, interval, activity}
  POST /api/v3/ledger/issue                          (operator+)  {activity, packet_ids, vintage}
  POST /api/v3/ledger/blocks/{serial_from}/first-transfer | transfer | use | cancel     (operator+)
  POST /api/v3/ledger/authorisations                 (admin)      Letter of Authorisation fields; validated like `data_ingest.load_authorisation`
  PUT  /api/v3/ledger/emission-factors               (admin)      {country: value, unit}  normalised to kg CO2/kWh
  POST /api/v3/ledger/reconcile                      (operator+)  {csv: text, header_map: {our: theirs}} -> 1-to-1 fingerprint match against a registry export
Every mutating call is appended to a hash-chained audit log (JSONL next to the snapshot) with the caller and a timestamp, and the ledger snapshot is written atomically after each
change. Paths: GRIDOS_LEDGER (snapshot, default ./ledger.json); the audit log is <snapshot>.audit.jsonl. Roles and tokens come from the v2 API (`/api/v2/login`). Single process,
single ledger: run one writer (a lock serialises requests); put it behind your own TLS terminator.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from gridos.l3_packets import article6 as A
from .v2 import require

router = APIRouter(prefix="/api/v3/ledger")
_lock = threading.Lock()
_state: dict = {"ledger": None, "path": None, "audit_head": ""}


def configure(path: str | None = None) -> None:
    """(Re)load the ledger from `path` (or start empty). Tests and deployments call this; the default comes from GRIDOS_LEDGER."""
    path = path or os.environ.get("GRIDOS_LEDGER", "ledger.json")
    _state["path"] = path
    if os.path.exists(path):
        _state["ledger"] = A.ledger_from_dict(json.loads(open(path).read()))
    else:
        _state["ledger"] = A.ITMOLedger()
    _state["audit_head"] = ""
    ap = path + ".audit.jsonl"
    if os.path.exists(ap):
        last = [ln for ln in open(ap).read().splitlines() if ln]
        _state["audit_head"] = json.loads(last[-1])["hash"] if last else ""


def _L() -> A.ITMOLedger:
    if _state["ledger"] is None:
        configure()
    return _state["ledger"]


def _persist(action: str, who: str, detail: dict) -> None:
    path = _state["path"]
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".ledger-", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(A.ledger_to_dict(_L()), f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)                                                                    # atomic: a crash leaves the old or the new snapshot, never half of one
    rec = {"t": time.time(), "who": who, "action": action, "detail": detail, "prev": _state["audit_head"]}
    rec["hash"] = hashlib.sha256(json.dumps({k: rec[k] for k in ("t", "who", "action", "detail", "prev")}, sort_keys=True, default=str).encode()).hexdigest()
    with open(path + ".audit.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    _state["audit_head"] = rec["hash"]


def _guard(fn):
    try:
        return fn()
    except A.Article6Error as e:
        raise HTTPException(409, str(e))
    except KeyError as e:
        raise HTTPException(404, f"unknown {e}")


class Receipt(BaseModel):
    packet_id: str
    src: str = Field(min_length=2, max_length=2)
    dst: str = Field(min_length=2, max_length=2)
    mwh: float = Field(gt=0)
    interval: str
    activity: str


class Issue(BaseModel):
    activity: str
    packet_ids: list[str] = Field(min_length=1)
    vintage: int


class Transfer(BaseModel):
    to: str = Field(min_length=2, max_length=2)
    qty: int | None = Field(default=None, gt=0)
    year: int = 2026


class Use(BaseModel):
    year: int = 2030


class AuthIn(BaseModel):
    authorising_party: str
    host_country: str = Field(min_length=2, max_length=2)
    activity_id: str
    vintage_from: int = Field(ge=2021)
    vintage_to: int
    cap_tco2e: float = Field(gt=0)
    authorised_uses: list[str] = ["NDC"]
    acquirers: list[str] | None = None
    letter_reference: str
    issue_date: str
    project_ef_kg_per_kwh: float = Field(default=0.0, ge=0)


class EFIn(BaseModel):
    values: dict[str, float]
    unit: str = "kg/kWh"
    official: bool = False


class ReconcileIn(BaseModel):
    csv: str
    header_map: dict[str, str] | None = None


@router.get("/health")
def health() -> dict:
    L = _L()
    return {"chain_ok": L.chain_ok(), "balance": L.ca_balance_check(), "blocks": len(L.blocks), "receipts": len(L.receipts)}


@router.get("/blocks")
def blocks(_: Annotated[dict, Depends(require("viewer"))]) -> list:
    return [{"serial_from": b.serial_from, "serial_to": b.serial_to, "qty": b.qty, "activity": b.activity, "host": b.host, "vintage": b.vintage, "holder": b.holder, "state": b.state}
            for b in sorted(_L().blocks, key=lambda x: x.serial_from)]


@router.get("/balance")
def balance(_: Annotated[dict, Depends(require("viewer"))]) -> dict:
    L = _L()
    countries = sorted({b.host for b in L.blocks} | {b.holder for b in L.blocks})
    return {**L.ca_balance_check(), "emissions_adjustment_by_country": {c: L.emissions_balance(c) for c in countries}}


@router.get("/btr/{year}")
def btr(year: int, _: Annotated[dict, Depends(require("viewer"))]) -> list:
    return _L().btr_structured_summary(year)


@router.get("/emission-factors")
def efs(_: Annotated[dict, Depends(require("viewer"))]) -> dict:
    return {"kg_per_kwh": _L().ef, "baseline_in": A.BASELINE_GRID_EF_KG_PER_KWH, "renewable": A.RENEWABLE_EF_KG_PER_KWH}


@router.get("/export/reconciliation.csv", response_class=PlainTextResponse)
def export_csv(_: Annotated[dict, Depends(require("viewer"))]) -> str:
    with tempfile.TemporaryDirectory() as d:
        A.export_reconciliation_csv(_L(), os.path.join(d, "r.csv"))
        return open(os.path.join(d, "r.csv")).read()


@router.get("/export/reconciliation.json")
def export_json(_: Annotated[dict, Depends(require("viewer"))]) -> dict:
    return json.loads(A.export_reconciliation_json(_L()))


@router.get("/verify")
def verify(_: Annotated[dict, Depends(require("viewer"))]) -> dict:
    return {"receipt_chain_ok": _L().chain_ok(), "balance": _L().ca_balance_check(), "audit_chain_ok": _audit_ok()}


def _audit_ok() -> bool:
    ap = (_state["path"] or "") + ".audit.jsonl"
    if not os.path.exists(ap):
        return True
    prev = ""
    for ln in open(ap).read().splitlines():
        r = json.loads(ln)
        h = hashlib.sha256(json.dumps({k: r[k] for k in ("t", "who", "action", "detail", "prev")}, sort_keys=True, default=str).encode()).hexdigest()
        if r["prev"] != prev or r["hash"] != h:
            return False
        prev = r["hash"]
    return True


@router.get("/audit")
def audit(_: Annotated[dict, Depends(require("viewer"))], limit: int = 100) -> list:
    ap = (_state["path"] or "") + ".audit.jsonl"
    return [json.loads(x) for x in open(ap).read().splitlines()[-limit:]] if os.path.exists(ap) else []


@router.post("/receipts")
def post_receipt(r: Receipt, who: Annotated[dict, Depends(require("operator"))]) -> dict:
    with _lock:
        rc = _guard(lambda: _L().receipt(r.packet_id, r.src.upper(), r.dst.upper(), r.mwh, r.interval, r.activity))
        _persist("receipt", who["sub"], r.model_dump())
    return {"packet_id": rc.packet_id, "hash": rc.hash}


@router.post("/issue")
def post_issue(i: Issue, who: Annotated[dict, Depends(require("operator"))]) -> dict:
    with _lock:
        b = _guard(lambda: _L().issue(i.activity, i.packet_ids, i.vintage))
        _persist("issue", who["sub"], {**i.model_dump(), "serial_from": b.serial_from, "qty": b.qty})
    return {"serial_from": b.serial_from, "serial_to": b.serial_to, "qty": b.qty}


@router.post("/blocks/{serial_from}/first-transfer")
def first_transfer(serial_from: int, t: Transfer, who: Annotated[dict, Depends(require("operator"))]) -> dict:
    with _lock:
        L = _L()
        b = _guard(lambda: L.first_transfer(A.block_at(L, serial_from), t.to.upper(), t.qty, t.year))
        _persist("first_transfer", who["sub"], {"serial_from": serial_from, **t.model_dump()})
    return {"serial_from": b.serial_from, "serial_to": b.serial_to, "holder": b.holder, "state": b.state}


@router.post("/blocks/{serial_from}/transfer")
def transfer(serial_from: int, t: Transfer, who: Annotated[dict, Depends(require("operator"))]) -> dict:
    with _lock:
        L = _L()
        b = _guard(lambda: L.transfer(A.block_at(L, serial_from), t.to.upper()))
        _persist("transfer", who["sub"], {"serial_from": serial_from, "to": t.to})
    return {"serial_from": b.serial_from, "holder": b.holder}


@router.post("/blocks/{serial_from}/use")
def use(serial_from: int, u: Use, who: Annotated[dict, Depends(require("operator"))]) -> dict:
    with _lock:
        L = _L()
        b = _guard(lambda: L.use_ndc(A.block_at(L, serial_from), u.year))
        _persist("use_ndc", who["sub"], {"serial_from": serial_from, "year": u.year})
    return {"serial_from": b.serial_from, "state": b.state, "balance": L.ca_balance_check()}


@router.post("/blocks/{serial_from}/cancel")
def cancel(serial_from: int, who: Annotated[dict, Depends(require("operator"))]) -> dict:
    with _lock:
        L = _L()
        b = _guard(lambda: L.cancel(A.block_at(L, serial_from)))
        _persist("cancel", who["sub"], {"serial_from": serial_from})
    return {"serial_from": b.serial_from, "state": b.state}


@router.post("/authorisations")
def post_auth(a: AuthIn, who: Annotated[dict, Depends(require("admin"))]) -> dict:
    if a.vintage_from > a.vintage_to:
        raise HTTPException(422, "vintage range invalid")
    with _lock:
        _L().authorize(A.Authorization(a.activity_id, a.host_country.upper(), a.vintage_from, a.vintage_to, a.cap_tco2e, tuple(a.authorised_uses),
                                       None if a.acquirers is None else tuple(x.upper() for x in a.acquirers), project_ef_kg_per_kwh=a.project_ef_kg_per_kwh))
        _persist("authorise", who["sub"], a.model_dump())
    return {"activity": a.activity_id, "cap_tco2e": a.cap_tco2e}


@router.put("/emission-factors")
def put_efs(e: EFIn, who: Annotated[dict, Depends(require("admin"))]) -> dict:
    from gridos.l5_intel.data_ingest import EF_TO_KG_PER_KWH
    k = EF_TO_KG_PER_KWH.get(e.unit.strip().upper())
    if k is None:
        raise HTTPException(422, f"unknown unit {e.unit}")
    if any(v * k > 1.3 or v < 0 for v in e.values.values()):
        raise HTTPException(422, "a factor is outside 0-1.3 kg/kWh: unit mix-up?")
    with _lock:
        _L().ef.update({c.upper(): v * k for c, v in e.values.items()})
        _persist("emission_factors", who["sub"], {"values": e.values, "unit": e.unit, "official": e.official})
    return {"kg_per_kwh": _L().ef, "official": e.official}


@router.post("/reconcile")
def reconcile(r: ReconcileIn, _: Annotated[dict, Depends(require("operator"))]) -> dict:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "reg.csv")
        open(p, "w").write(r.csv)
        try:
            return A.match_registry_csv(_L(), p, r.header_map)
        except (KeyError, ValueError) as e:
            raise HTTPException(422, f"registry CSV does not have the expected columns: {e}")
