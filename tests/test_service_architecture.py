"""Service layer, REST/SSE adapter, and the architecture rule: engine <- service <- adapters <- dashboard (no arrow back)."""
import ast
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from gridos.l2_mesh.hsm import SoftHsm
from gridos.l2_mesh.zerotrust import CommandGate, Role, TrustRegistry, sign_command
from gridos.service import GridOSService, ServiceError

SRC = Path(__file__).resolve().parents[1] / "src" / "gridos"


def _imports(path: Path) -> set:
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(("." * n.level) + n.module)
    return out


def test_engine_never_imports_the_api_package_or_a_web_framework():
    bad = []
    for p in SRC.rglob("*.py"):
        rel = p.relative_to(SRC).parts
        if rel[0] in ("api",):
            continue
        for m in _imports(p):
            top = m.lstrip(".").split(".")[0]
            if m.startswith("gridos.api") or m in (".api",) or top in ("fastapi", "starlette", "uvicorn", "flask"):
                # tolerated: the CLI starts the server by name, the fuzz targets reuse the pure scenario builder, the demo offers --serve
                if p.name in ("cli.py", "fuzz_targets.py", "master.py"):
                    continue
                bad.append((str(p.relative_to(SRC)), m))
    assert not bad, bad


def test_service_and_stdlib_adapter_need_no_web_framework():
    for f in (SRC / "service.py", SRC / "api" / "stdlib_server.py"):
        assert not {m.split(".")[0] for m in _imports(f)} & {"fastapi", "starlette", "uvicorn", "pydantic", "flask"}, f


def test_dashboard_page_only_talks_http():
    html = (SRC / "api" / "static" / "dashboard.html").read_text(encoding="utf-8")
    assert "fetch(" in html and "import gridos" not in html and "require(" not in html


def _gate(clock):
    h = SoftHsm("p"); h.login("p"); pub = h.generate("a")
    reg = TrustRegistry(); reg.enrol("a", pub, Role("scada", frozenset({"SET_POINT", "OPEN_BREAKER"}), ("gas",), 100.0, rate_per_min=100))
    return h, CommandGate(reg, clock=clock)


def _pts(t, f=50.0, nan=False):
    return [{"quantity": "frequency", "sensor": k, "value": float("nan") if nan else f + d, "ts": t} for k, d in (("a", 0.0), ("b", 0.002), ("c", -0.002))]


def test_service_modes_and_command_policy():
    t = [1000.0]; h, gate = _gate(lambda: t[0]); s = GridOSService(gate=gate, clock=lambda: t[0], recover_n=3, operation_mode="CLOSED_LOOP")
    s.remember_setpoints({"gas-1": 80.0})
    for _ in range(3):
        t[0] += 0.1; r = s.ingest(_pts(t[0]))
    assert r["decision"]["mode"] == "NORMAL" and r["accepted"] == 3
    env = sign_command(h, "a", "a", 1, {"kind": "SET_POINT", "target": "gas-1", "value": 90.0, "reason": ""}, ts=t[0])
    out = s.command(env); assert out["accepted"] and out["release"]
    for _ in range(40):                                                   # data dies for long enough
        t[0] += 0.2; r = s.ingest(_pts(t[0], nan=True))
    assert r["decision"]["mode"] == "SAFE" and r["decision"]["setpoint_policy"] == "frozen"
    env2 = sign_command(h, "a", "a", 2, {"kind": "SET_POINT", "target": "gas-1", "value": 99.0, "reason": ""}, ts=t[0])
    out = s.command(env2); assert out["accepted"] and not out["release"] and "SAFE" in out["reason"]     # valid signature, refused by mode
    env3 = sign_command(h, "a", "a", 3, {"kind": "SET_POINT", "target": "gas-1", "value": 99.0, "reason": ""}, ts=t[0]); env3["cmd"]["value"] = 5.0
    assert not s.command(env3)["accepted"] and s.status()["gate_log_intact"]


def test_service_without_trust_registry_refuses_every_command():
    assert GridOSService().command({"cmd": {}})["accepted"] is False


def test_service_rejects_malformed_requests_without_raising():
    s = GridOSService()
    r = s.ingest([{"nope": 1}, {"quantity": "frequency", "sensor": "a", "value": "x"}, {"quantity": "ghost", "sensor": "a", "value": 1}, 5, None])
    assert r["accepted"] == 0 and r["rejected"] == 5
    with pytest.raises(ServiceError):
        s.ingest("not a list")
    with pytest.raises(ServiceError):
        s.run_scenario("rm -rf")


@pytest.fixture
def server():
    from gridos.api.stdlib_server import make_server
    t = [1000.0]; h, gate = _gate(lambda: t[0])
    svc = GridOSService(gate=gate, clock=lambda: t[0])
    srv = make_server(svc, "127.0.0.1", 0, token="s3cret")
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", svc, t
    srv.shutdown(); srv.server_close()


def _call(base, path, body=None, token="s3cret"):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_rest_contract_auth_and_limits(server):
    base, svc, t = server
    assert _call(base, "/v1/health", token=None)[0] == 200
    assert _call(base, "/v1/status", token=None)[0] == 401 and _call(base, "/v1/status", token="wrong")[0] == 401
    code, cat = _call(base, "/v1/catalog"); assert code == 200 and cat["region"] and "safe-mode" in cat["scenarios"]["robustness"]
    code, r = _call(base, "/v1/measurements", {"points": _pts(t[0])}); assert code == 200 and r["accepted"] == 3
    assert _call(base, "/v1/measurements", {"points": "x"})[0] == 400
    assert _call(base, "/v1/scenario/not-a-scenario", {})[0] == 400
    code, r = _call(base, "/v1/scenario/network-down", {}); assert code == 200 and r["network-down"]["blackout_avoided"] if "network-down" in r else r["blackout_avoided"]
    code, r = _call(base, "/v1/link", {"up": False}); assert code == 200
    assert _call(base, "/v1/nothing")[0] == 404
    req = urllib.request.Request(base + "/v1/measurements", data=b"x" * 2_000_000, headers={"Authorization": "Bearer s3cret"})
    with pytest.raises(Exception):
        urllib.request.urlopen(req, timeout=10)


def test_sse_stream_delivers_status_events(server):
    base, _, _ = server
    req = urllib.request.Request(base + "/v1/events?count=2&interval=0.05", headers={"Authorization": "Bearer s3cret"})
    with urllib.request.urlopen(req, timeout=10) as r:
        text = r.read().decode()
    assert text.count("event: status") == 2 and '"mode"' in text


def test_non_loopback_bind_needs_a_token():
    from gridos.api.stdlib_server import make_server
    with pytest.raises(ValueError):
        make_server(GridOSService(), "0.0.0.0", 0, token=None)
