"""Native ports and the TypeScript dashboard stay in step with the Python reference.

* conformance vectors on disk == a fresh run of tools/native_conformance.py (so Rust/Go tests replay what Python currently produces);
* UI fixtures on disk == the live API responses (so the TypeScript contract test renders what the server currently returns);
* the built dashboard is served at /ui when present.
Rust/Go/Node toolchains are exercised by CI (.github/workflows/native.yml) and `make native-test`; here only the Python side is checked.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_conformance_vectors_are_current(monkeypatch):
    nc = _load("native_conformance")
    monkeypatch.setattr(sys, "argv", ["native_conformance.py", "--check"])
    assert nc.main() == 0, "run: python tools/native_conformance.py"


def test_conformance_vectors_cover_every_branch_class():
    import json
    v = json.loads((ROOT / "native" / "conformance" / "meter.json").read_text())
    verdicts = {s["verdict"] for q in v["frames"] for s in q["steps"]}
    assert verdicts == {"accepted", "short", "bad_header", "unknown_meter", "bad_tag", "replay", "stale", "invalid"}
    bs = json.loads((ROOT / "native" / "conformance" / "blackstart.json").read_text())
    assert any(c["violations"] for c in bs["cases"]) and any(c["complete_reachable"] for c in bs["cases"]) and any(c["stalled"] for c in bs["cases"])


def test_ui_fixtures_match_the_api():
    pytest.importorskip("httpx")
    fx = _load("ui_fixtures")
    import sys as _s
    old = _s.argv
    _s.argv = ["ui_fixtures.py", "--check"]
    try:
        assert fx.main() == 0, "run: python tools/ui_fixtures.py"
    finally:
        _s.argv = old


def test_built_dashboard_is_served_at_ui():
    pytest.importorskip("httpx")
    if not (ROOT / "src" / "gridos" / "api" / "static" / "app" / "index.html").exists():
        pytest.skip("ui not built (cd ui && npm ci && npm run build)")
    from fastapi.testclient import TestClient
    from gridos.api.app import app
    r = TestClient(app).get("/ui/")
    assert r.status_code == 200 and '<div id="root">' in r.text
