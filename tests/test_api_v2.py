import pytest
from fastapi.testclient import TestClient

from gridos.api import v2
from gridos.api.app import app
from gridos.api.auth import AuthError, LoginThrottle, TokenService, UserStore, hash_password, verify_password
from gridos.api.scenario_builder import TEMPLATE, Run, ScenarioSpec, run_to_end


@pytest.fixture
def client(tmp_path):
    now = [1_000_000.0]
    v2.configure(str(tmp_path / "users.json"), secret="test-secret-key", iters=1000, ttl_s=600, clock=lambda: now[0])
    v2.state["users"].add("root", "correct-horse-1", "admin")
    v2.state["users"].add("olga", "operator-pass-1", "operator")
    v2.state["users"].add("vic", "viewer-pass-123", "viewer")
    c = TestClient(app)
    c.now = now
    return c


def tok(c, u, p):
    r = c.post("/api/v2/login", json={"username": u, "password": p})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


# ---------------------------------------------------------------- auth units
def test_password_hash_roundtrip_and_salting():
    a, b = hash_password("s3cretpass!", 1000), hash_password("s3cretpass!", 1000)
    assert a != b and verify_password("s3cretpass!", a) and not verify_password("nope", a) and not verify_password("x", "garbage")


def test_token_service_rejects_tamper_expiry_and_alg_none():
    now = [100.0]
    ts = TokenService("k", ttl_s=10, clock=lambda: now[0])
    t, _ = ts.issue("u", "operator")
    assert ts.verify(t)["role"] == "operator"
    h, b, s = t.split(".")
    import base64, json
    forged = base64.urlsafe_b64encode(json.dumps({"sub": "u", "role": "admin", "exp": 10**10}).encode()).rstrip(b"=").decode()
    with pytest.raises(AuthError):
        ts.verify(f"{h}.{forged}.{s}")
    none = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode()
    with pytest.raises(AuthError):
        ts.verify(f"{none}.{b}.")
    with pytest.raises(AuthError):
        TokenService("other").verify(t)
    now[0] = 111.0
    with pytest.raises(AuthError, match="expired"):
        ts.verify(t)
    for bad in ("", "a.b", "a.b.c.d", "!!!"):
        with pytest.raises(AuthError):
            ts.verify(bad)


def test_user_store_rules(tmp_path):
    u = UserStore(str(tmp_path / "u.json"), 1000)
    with pytest.raises(AuthError):
        u.add("bob", "short", "viewer")
    with pytest.raises(AuthError):
        u.add("bob", "long-enough-pass", "superuser")
    with pytest.raises(AuthError):
        u.add("bad name!", "long-enough-pass", "viewer")
    u.add("bob", "long-enough-pass", "viewer")
    assert UserStore(str(tmp_path / "u.json"), 1000).check("bob", "long-enough-pass") == "viewer"            # persisted
    assert u.check("bob", "wrong") is None and u.check("nobody", "x" * 12) is None
    assert "long-enough-pass" not in (tmp_path / "u.json").read_text()


# ---------------------------------------------------------------- HTTP
def test_login_lockout_and_wrong_credentials(client):
    for _ in range(5):
        assert client.post("/api/v2/login", json={"username": "vic", "password": "bad"}).status_code == 401
    assert client.post("/api/v2/login", json={"username": "vic", "password": "viewer-pass-123"}).status_code == 429      # locked even for the right password
    client.now[0] += 61
    assert client.post("/api/v2/login", json={"username": "vic", "password": "viewer-pass-123"}).status_code == 200


def test_roles_gate_every_endpoint(client):
    v, o, a = tok(client, "vic", "viewer-pass-123"), tok(client, "olga", "operator-pass-1"), tok(client, "root", "correct-horse-1")
    assert client.get("/api/v2/me").status_code == 401 and client.get("/api/v2/me", headers={"Authorization": "Bearer junk"}).status_code == 401
    assert client.get("/api/v2/me", headers=v).json()["role"] == "viewer"
    assert client.get("/api/v2/scenario/template", headers=v).status_code == 200
    assert client.post("/api/v2/scenario/validate", json=TEMPLATE, headers=v).status_code == 403
    assert client.post("/api/v2/scenario/validate", json=TEMPLATE, headers=o).status_code == 200
    assert client.get("/api/v2/users", headers=o).status_code == 403 and client.get("/api/v2/users", headers=a).status_code == 200
    assert client.post("/api/v2/users", json={"username": "new", "password": "another-pass-1", "role": "viewer"}, headers=o).status_code == 403
    assert client.post("/api/v2/users", json={"username": "new", "password": "another-pass-1", "role": "viewer"}, headers=a).status_code == 201
    assert client.post("/api/v2/users", json={"username": "new2", "password": "short", "role": "viewer"}, headers=a).status_code == 400
    assert client.delete("/api/v2/users/root", headers=a).status_code == 400            # not yourself / not the last admin
    assert client.delete("/api/v2/users/new", headers=a).status_code == 200


def test_expired_token_is_refused(client):
    v = tok(client, "vic", "viewer-pass-123")
    client.now[0] += 601
    assert client.get("/api/v2/me", headers=v).status_code == 401


def test_scenario_validation_reports_where_and_why(client):
    o = tok(client, "olga", "operator-pass-1")
    bad = {**TEMPLATE, "areas": [{**TEMPLATE["areas"][0], "load_mw": 5000}, TEMPLATE["areas"][1]]}
    r = client.post("/api/v2/scenario/validate", json=bad, headers=o)
    assert r.status_code == 422 and "below 102" in str(r.json())
    for mut, frag in (({"events": [{"t": 1, "type": "unit_trip", "area": "North"}]}, "needs"), ({"events": [{"t": 1, "type": "unit_trip", "area": "North", "unit": "zzz"}]}, "not in area"),
                      ({"duration_s": 9999}, "less than or equal"), ({"areas": []}, "at least 1"), ({"bogus": 1}, "Extra"),
                      ({"ties": [{"a": "North", "b": "Nowhere"}]}, "unknown")):
        r = client.post("/api/v2/scenario/validate", json={**TEMPLATE, **mut}, headers=o)
        assert r.status_code == 422 and frag in str(r.json()), (mut, r.json())


def test_scenario_run_returns_physically_sensible_frames(client):
    o = tok(client, "olga", "operator-pass-1")
    r = client.post("/api/v2/scenario/run", json=TEMPLATE, headers=o).json()
    s = r["summary"]
    assert s["nadir_hz"]["North"] < 49.9 and s["nadir_hz"]["North"] <= s["nadir_hz"]["South"] + 1e-9 and not s["blackout"]
    assert any("gas-1" in e[2] for e in s["events"]) and len(r["frames"]) > 100
    assert r["frames"][0]["f_hz"]["North"] == pytest.approx(50.0, abs=0.01)


def test_scenario_builder_events_hvdc_and_limits():
    spec = {**TEMPLATE, "areas": [TEMPLATE["areas"][0], {**TEMPLATE["areas"][1], "f_nom": 60.0}], "ties": [],
            "hvdc": [{"from_area": "South", "to_area": "North", "rating_mw": 100, "order_mw": 50, "mode": "FREQ_SUPPORT", "droop_mw_per_pu": 20000}],
            "events": [{"t": 2, "type": "hvdc_order", "link": 0, "mw": 80}, {"t": 4, "type": "renewable_drop", "area": "South", "factor": 0.5}, {"t": 6, "type": "load_step", "area": "North", "mw": 40}]}
    spec["areas"][1]["units"][0]["mw"] = 400
    r = Run(ScenarioSpec.model_validate(spec))
    while not r.done:
        f = r.advance(0.5)
    assert any("HVDC 0 ordered" in e[2] for e in r.log) and abs(f["hvdc_mw"][0]) > 1
    with pytest.raises(Exception):
        ScenarioSpec.model_validate({**TEMPLATE, "ties": [{"a": "North", "b": "South", "initial_flow_mw": 1e6, "stiffness_mw_rad": 400}]})


# ---------------------------------------------------------------- WebSocket
def _auth(ws, token):
    ws.send_json({"type": "auth", "token": token})
    return ws.receive_json()


def test_websocket_requires_auth_first(client):
    with client.websocket_connect("/ws/v2/stream") as ws:
        ws.send_json({"type": "start"})
        assert ws.receive_json()["code"] == "auth_required"
    with client.websocket_connect("/ws/v2/stream") as ws:
        assert _auth(ws, "garbage")["code"] == "auth_failed"


def test_websocket_streams_frames_then_summary_for_a_viewer(client):
    t = tok(client, "vic", "viewer-pass-123")["Authorization"][7:]
    spec = dict(TEMPLATE); spec["duration_s"] = 3
    with client.websocket_connect("/ws/v2/stream") as ws:
        assert _auth(ws, t)["role"] == "viewer"
        ws.send_json({"type": "start", "speed": 200})
        assert ws.receive_json()["type"] == "started"
        frames, last = 0, None
        while True:
            m = ws.receive_json()
            if m["type"] == "frame":
                frames += 1; assert 0 < m["t"] <= 30.0 and "North" in m["f_hz"]
            else:
                last = m; break
        assert frames >= 290 and last["type"] == "done" and last["t"] >= 29.9


def test_viewers_cannot_bring_their_own_scenario_or_inject(client):
    t = tok(client, "vic", "viewer-pass-123")["Authorization"][7:]
    with client.websocket_connect("/ws/v2/stream") as ws:
        _auth(ws, t); ws.send_json({"type": "start", "scenario": TEMPLATE})
        assert ws.receive_json()["code"] == "forbidden"
    with client.websocket_connect("/ws/v2/stream") as ws:
        _auth(ws, t); ws.send_json({"type": "start", "speed": 1}); ws.receive_json()
        ws.send_json({"type": "inject", "event": {"type": "load_step", "area": "North", "mw": 10}})
        seen = []
        for _ in range(5):
            m = ws.receive_json(); seen.append(m["type"])
            if m["type"] == "error":
                assert m["code"] == "forbidden"; break
        assert "error" in seen
        ws.send_json({"type": "stop"})


def test_operator_injects_an_event_into_a_live_run_and_the_frequency_responds(client):
    t = tok(client, "olga", "operator-pass-1")["Authorization"][7:]
    spec = {**TEMPLATE, "duration_s": 20, "events": []}
    with client.websocket_connect("/ws/v2/stream") as ws:
        _auth(ws, t); ws.send_json({"type": "start", "scenario": spec, "speed": 200}); ws.receive_json()
        ws.send_json({"type": "inject", "event": {"type": "unit_trip", "area": "North", "unit": "gas-1"}})
        ev, fmin = None, 50.0
        while True:
            m = ws.receive_json()
            if m["type"] == "injected":
                ev = m
            elif m["type"] == "frame":
                fmin = min(fmin, m["f_hz"]["North"])
            elif m["type"] in ("done", "error"):
                end = m; break
        assert ev and "gas-1" in ev["detail"] and fmin < 49.9 and end["type"] == "done"


def test_bad_injection_and_bad_scenario_are_rejected_without_killing_the_server(client):
    t = tok(client, "olga", "operator-pass-1")["Authorization"][7:]
    with client.websocket_connect("/ws/v2/stream") as ws:
        _auth(ws, t); ws.send_json({"type": "start", "scenario": {"areas": []}})
        assert ws.receive_json()["code"] == "invalid_scenario"
    with client.websocket_connect("/ws/v2/stream") as ws:
        _auth(ws, t); ws.send_json({"type": "start", "speed": 1}); ws.receive_json()
        ws.send_json({"type": "inject", "event": {"type": "unit_trip", "area": "North", "unit": "nope"}})
        codes = []
        for _ in range(6):
            m = ws.receive_json(); codes.append(m.get("code"))
            if m["type"] == "error":
                break
        assert "invalid_event" in codes
        ws.send_json({"type": "stop"})
    assert client.get("/health").status_code == 200


def test_stream_limit(client):
    v2.state["max_streams"] = 0
    t = tok(client, "vic", "viewer-pass-123")["Authorization"][7:]
    with client.websocket_connect("/ws/v2/stream") as ws:
        _auth(ws, t); ws.send_json({"type": "start"})
        assert ws.receive_json()["code"] == "too_many_streams"


def test_strict_mode_puts_legacy_endpoints_behind_the_viewer_role(client, monkeypatch):
    assert client.get("/regions").status_code == 200                                    # default: open, as in v0.6
    monkeypatch.setenv("GRIDOS_AUTH", "strict")
    assert client.get("/regions").status_code == 401 and client.get("/health").status_code == 200 and client.get("/").status_code == 200
    assert client.get("/regions", headers=tok(client, "vic", "viewer-pass-123")).status_code == 200


def test_dashboard_page_contains_the_v2_panel(client):
    html = client.get("/").text
    assert 'id="p_v2"' in html and "/ws/v2/stream" in html and "localStorage" not in html.split('id="p_v2"')[1]        # token kept in memory only
