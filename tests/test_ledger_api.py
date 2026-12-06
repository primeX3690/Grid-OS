import json

import pytest
from fastapi.testclient import TestClient
from gridos.api import ledger_api, v2
from gridos.api.app import app


@pytest.fixture
def c(tmp_path):
    v2.configure(str(tmp_path / "users.json"), secret="test-secret-key", iters=1000, ttl_s=600)
    for u, p, r in (("root", "correct-horse-1", "admin"), ("olga", "operator-pass-1", "operator"), ("vic", "viewer-pass-123", "viewer")):
        v2.state["users"].add(u, p, r)
    ledger_api.configure(str(tmp_path / "ledger.json"))
    cl = TestClient(app)
    cl.h = {}
    for u, p in (("root", "correct-horse-1"), ("olga", "operator-pass-1"), ("vic", "viewer-pass-123")):
        cl.h[u] = {"Authorization": "Bearer " + cl.post("/api/v2/login", json={"username": u, "password": p}).json()["token"]}
    cl.path = tmp_path / "ledger.json"
    return cl


AUTH = {"authorising_party": "NP focal point", "host_country": "NP", "activity_id": "NP-HYDRO-001", "vintage_from": 2026, "vintage_to": 2028, "cap_tco2e": 1e6,
        "authorised_uses": ["NDC"], "acquirers": ["IN"], "letter_reference": "LoA-1", "issue_date": "2026-01-01"}


def flow(c):
    assert c.post("/api/v3/ledger/authorisations", json=AUTH, headers=c.h["root"]).status_code == 200
    for i in range(3):
        r = c.post("/api/v3/ledger/receipts", json={"packet_id": f"p{i}", "src": "np", "dst": "in", "mwh": 5000, "interval": f"i{i}", "activity": "NP-HYDRO-001"}, headers=c.h["olga"])
        assert r.status_code == 200, r.text
    r = c.post("/api/v3/ledger/issue", json={"activity": "NP-HYDRO-001", "packet_ids": ["p0", "p1", "p2"], "vintage": 2026}, headers=c.h["olga"])
    assert r.status_code == 200 and r.json()["qty"] == 10650
    return r.json()["serial_from"]


def test_roles_are_enforced(c):
    assert c.get("/api/v3/ledger/blocks").status_code == 401
    assert c.post("/api/v3/ledger/authorisations", json=AUTH, headers=c.h["olga"]).status_code == 403              # operator cannot authorise
    assert c.post("/api/v3/ledger/receipts", json={"packet_id": "x", "src": "NP", "dst": "IN", "mwh": 1, "interval": "i", "activity": "a"}, headers=c.h["vic"]).status_code == 403
    assert c.get("/api/v3/ledger/blocks", headers=c.h["vic"]).status_code == 200
    assert c.get("/api/v3/ledger/health").json()["chain_ok"]


def test_full_lifecycle_balance_exports_and_validation_errors(c):
    s = flow(c)
    assert c.post(f"/api/v3/ledger/blocks/{s}/first-transfer", json={"to": "IN", "qty": 6000, "year": 2026}, headers=c.h["olga"]).status_code == 200
    u = c.post(f"/api/v3/ledger/blocks/{s}/use", json={"year": 2030}, headers=c.h["olga"])
    assert u.status_code == 200 and u.json()["balance"]["consistent"]
    assert c.post(f"/api/v3/ledger/blocks/{s}/use", json={"year": 2030}, headers=c.h["olga"]).status_code == 409           # a unit is used once
    assert c.post("/api/v3/ledger/receipts", json={"packet_id": "p0", "src": "NP", "dst": "IN", "mwh": 1, "interval": "i", "activity": "NP-HYDRO-001"}, headers=c.h["olga"]).status_code == 409
    assert c.post("/api/v3/ledger/issue", json={"activity": "none", "packet_ids": ["p0"], "vintage": 2026}, headers=c.h["olga"]).status_code == 409
    assert c.post(f"/api/v3/ledger/blocks/999999/use", json={}, headers=c.h["olga"]).status_code == 409
    bal = c.get("/api/v3/ledger/balance", headers=c.h["vic"]).json()
    assert bal["emissions_adjustment_by_country"] == {"IN": -6000, "NP": 6000} and bal["consistent"]
    btr = c.get("/api/v3/ledger/btr/2026", headers=c.h["vic"]).json()
    assert btr[0]["first_transferred"] == 6000 and btr[0]["used"] == 6000
    csv_text = c.get("/api/v3/ledger/export/reconciliation.csv", headers=c.h["vic"]).text
    assert csv_text.splitlines()[0].startswith("row_id,serial_from") and len(csv_text.splitlines()) == 3
    assert len(c.get("/api/v3/ledger/export/reconciliation.json", headers=c.h["vic"]).json()["records"]) == 2
    rec = c.post("/api/v3/ledger/reconcile", json={"csv": csv_text}, headers=c.h["olga"]).json()
    assert rec["one_to_one"] and rec["matched"] == 2
    short = "\n".join(csv_text.splitlines()[:2]) + "\n"
    assert not c.post("/api/v3/ledger/reconcile", json={"csv": short}, headers=c.h["olga"]).json()["one_to_one"]
    assert c.post("/api/v3/ledger/reconcile", json={"csv": "a,b\n1,2\n"}, headers=c.h["olga"]).status_code == 422


def test_snapshot_survives_a_restart_and_audit_log_is_chained_and_tamper_evident(c):
    s = flow(c)
    c.post(f"/api/v3/ledger/blocks/{s}/first-transfer", json={"to": "IN", "qty": 100}, headers=c.h["olga"])
    before = c.get("/api/v3/ledger/blocks", headers=c.h["vic"]).json()
    ledger_api.configure(str(c.path))                                                                       # restart: reload snapshot and audit head
    assert c.get("/api/v3/ledger/blocks", headers=c.h["vic"]).json() == before
    c.post("/api/v3/ledger/receipts", json={"packet_id": "q", "src": "NP", "dst": "IN", "mwh": 10, "interval": "z", "activity": "NP-HYDRO-001"}, headers=c.h["olga"])
    v = c.get("/api/v3/ledger/verify", headers=c.h["vic"]).json()
    assert v["audit_chain_ok"] and v["receipt_chain_ok"] and v["balance"]["consistent"]
    log = c.get("/api/v3/ledger/audit", headers=c.h["vic"]).json()
    assert [x["action"] for x in log][:2] == ["authorise", "receipt"] and log[-1]["who"] == "olga"
    ap = str(c.path) + ".audit.jsonl"
    lines = open(ap).read().splitlines()
    r = json.loads(lines[1]); r["detail"]["mwh"] = 1
    lines[1] = json.dumps(r)
    open(ap, "w").write("\n".join(lines) + "\n")
    assert not c.get("/api/v3/ledger/verify", headers=c.h["vic"]).json()["audit_chain_ok"]


def test_emission_factor_update_normalises_units_and_rejects_unit_mixups(c):
    assert c.put("/api/v3/ledger/emission-factors", json={"values": {"in": 710.0}, "unit": "g/kWh", "official": True}, headers=c.h["olga"]).status_code == 403
    r = c.put("/api/v3/ledger/emission-factors", json={"values": {"in": 710.0}, "unit": "g/kWh", "official": True}, headers=c.h["root"])
    assert r.status_code == 200 and r.json()["kg_per_kwh"]["IN"] == pytest.approx(0.71)
    assert c.put("/api/v3/ledger/emission-factors", json={"values": {"in": 710.0}, "unit": "kg/kWh"}, headers=c.h["root"]).status_code == 422
    assert c.put("/api/v3/ledger/emission-factors", json={"values": {"in": 1.0}, "unit": "furlongs"}, headers=c.h["root"]).status_code == 422
    assert c.get("/api/v3/ledger/emission-factors", headers=c.h["vic"]).json()["baseline_in"] == 0.71
