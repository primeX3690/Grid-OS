"""Edition-based licence enforcement: signature, expiry, tamper, route gating (403 LicenseScopeError), worker isolation, every route mapped."""
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gridos import licensing as L
from gridos.licensing.editions import ALL_MODULES, EDITIONS, MODULES_BY_EDITION, ROUTE_MODULES, module_for_path

NOW = 1_800_000_000.0
PRIV, PUB = L.keygen()


def mgr(edition, **kw):
    tok = L.issue(PRIV, "Acme DISCOM", edition, 30, now=NOW, **kw.pop("issue", {}))
    return L.LicenseManager(tok, PUB, mode="enforced", clock=lambda: NOW + 10, **kw)


def test_edition_matrix_is_exactly_as_specified():
    d = MODULES_BY_EDITION
    assert {"dlms_meter", "atc_theft", "dtr_health", "vvo_cvr", "flisr", "cerc_dsm", "cascade_guard", "utility_protocols"} == set(d["DISCOM_UTILITY"])
    assert "dlr" in d["TRANSMISSION_ISO"] and "dlr" not in d["DISCOM_UTILITY"] and "atc_theft" not in d["TRANSMISSION_ISO"]
    assert not set(d["DATACENTER_MICROGRID"]) & (set(d["DISCOM_UTILITY"]) | set(d["TRANSMISSION_ISO"]))
    assert set(d["ENTERPRISE_FULL"]) == set(ALL_MODULES) and "SOLAR_WIND_IPP" in EDITIONS


@pytest.mark.parametrize("edition", [e for e in EDITIONS])
def test_each_edition_allows_only_its_modules(edition):
    m = mgr(edition)
    for mod in ALL_MODULES:
        assert m.allows(mod) == (mod in MODULES_BY_EDITION[edition]), (edition, mod)
    assert m.allows("core")
    locked = [x for x in ALL_MODULES if x not in MODULES_BY_EDITION[edition]]
    if locked:
        with pytest.raises(L.LicenseScopeError) as ei:
            m.require(locked[0])
        assert ei.value.module == locked[0] and ei.value.edition == edition


def test_signature_tamper_expiry_nbf_wrong_key_and_hw_binding():
    good = L.issue(PRIV, "c", "DISCOM_UTILITY", 1, now=NOW)
    mk = lambda tok, clock=NOW + 5, pub=PUB, **kw: L.LicenseManager(tok, pub, mode="enforced", clock=lambda: clock, **kw)
    assert mk(good).state().edition == "DISCOM_UTILITY"
    head, p, s = good.split(".")
    import base64, json
    claims = json.loads(base64.urlsafe_b64decode(p + "=="))
    claims["edition"] = "ENTERPRISE_FULL"
    forged_p = base64.urlsafe_b64encode(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode()).rstrip(b"=").decode()
    assert mk(f"{head}.{forged_p}.{s}").state().edition == "UNLICENSED"             # edition upgrade by editing the payload fails
    assert mk(good, clock=NOW + 2 * 86400).state().edition == "UNLICENSED"          # expired
    assert "expired" in mk(good, clock=NOW + 2 * 86400).state().error
    assert mk(good, clock=NOW - 100).state().edition == "UNLICENSED"                # not yet valid
    other_pub = L.keygen()[1]
    assert mk(good, pub=other_pub).state().edition == "UNLICENSED"                  # signed by someone else
    assert mk("garbage").state().edition == "UNLICENSED" and mk(None).state().edition == "UNLICENSED"
    bound = L.issue(PRIV, "c", "DISCOM_UTILITY", 1, now=NOW, hw="BOX-1")
    assert mk(bound, hw_id="BOX-2").state().edition == "UNLICENSED" and mk(bound, hw_id="BOX-1").state().edition == "DISCOM_UTILITY"
    jt = L.issue(PRIV, "c", "DISCOM_UTILITY", 1, now=NOW, jti="J1")
    assert mk(jt, revoked_jti=frozenset({"J1"})).state().edition == "UNLICENSED"


def test_expiry_takes_effect_without_restart():
    t = [NOW + 1]
    tok = L.issue(PRIV, "c", "TRANSMISSION_ISO", 1, now=NOW)
    m = L.LicenseManager(tok, PUB, mode="enforced", clock=lambda: t[0])
    assert m.allows("dlr")
    t[0] = NOW + 86400 + 1
    assert not m.allows("dlr")


def test_mode_defaults(monkeypatch):
    monkeypatch.delenv("GRIDOS_LICENSE_MODE", raising=False); monkeypatch.delenv("GRIDOS_ENV", raising=False)
    assert L.LicenseManager(None, None).state().mode == "sandbox"                    # dev / evaluation convenience
    monkeypatch.setenv("GRIDOS_ENV", "production")
    s = L.LicenseManager(None, None).state()
    assert s.mode == "enforced" and s.edition == "UNLICENSED" and not s.modules      # production never falls back to open
    monkeypatch.delenv("GRIDOS_ENV")
    assert L.LicenseManager(L.issue(PRIV, "c", "DISCOM_UTILITY", 1, now=NOW), PUB, clock=lambda: NOW + 1).mode == "enforced"


def _client(m):
    app = FastAPI()
    from gridos.api import modules_api
    app.include_router(modules_api.router)
    from gridos.api.license_gate import install
    install(app, m)
    return TestClient(app)


DLR_BODY = {"current_a": 800, "weather": [{"ta_c": 30, "wind_ms": 2.0, "wind_from_deg": 90, "sun_wm2": 900}]}


def test_locked_routes_return_403_licensescopeerror_and_unlocked_work():
    disc = _client(mgr("DISCOM_UTILITY"))
    r = disc.post("/api/v4/dlr/rate", json=DLR_BODY)                                 # transmission module on a DISCOM licence
    assert r.status_code == 403 and r.json()["error"] == "LicenseScopeError" and r.json()["module"] == "dlr"
    assert disc.post("/api/v4/dtr/health", json={"load_pu": [1.0] * 8, "ambient_c": [30.0] * 8}).status_code == 200
    assert disc.post("/api/v4/vvo/optimise", json={"loading": 0.45}).status_code == 200
    assert disc.get("/api/license").status_code == 200                                  # UI bootstrap is never gated
    iso = _client(mgr("TRANSMISSION_ISO"))
    ok = iso.post("/api/v4/dlr/rate", json=DLR_BODY)
    assert ok.status_code == 200 and ok.json()["ampacity_a"] > 800
    assert iso.post("/api/v4/atc/audit", json={"dtr_kwh": [1] * 5, "consumer_kwh": [[1]] * 5}).status_code == 403     # retail theft locked on ISO
    dc = _client(mgr("DATACENTER_MICROGRID"))
    assert dc.post("/api/v4/dlr/rate", json=DLR_BODY).status_code == 403 and dc.post("/api/v4/vvo/optimise", json={}).status_code == 403
    full = _client(mgr("ENTERPRISE_FULL"))
    assert full.post("/api/v4/dlr/rate", json=DLR_BODY).status_code == 200 and full.post("/api/v4/vvo/optimise", json={}).status_code == 200


def test_unlicensed_enforced_gets_core_only_and_license_endpoint_reports_it():
    c = _client(L.LicenseManager(None, None, mode="enforced"))
    assert c.post("/api/v4/dlr/rate", json=DLR_BODY).status_code == 403
    d = c.get("/api/license").json()
    assert d["edition"] == "UNLICENSED" and d["modules"] == [] and set(d["locked"]) == set(ALL_MODULES)


def test_license_endpoint_lists_locked_modules_for_ui():
    d = _client(mgr("RENEWABLE_EV_VPP")).get("/api/license").json()
    assert d["edition"] == "RENEWABLE_EV_VPP" and "derms_vpp" in d["modules"] and "dlr" in d["locked"] and d["customer"] == "Acme DISCOM"


def test_every_v4_and_legacy_route_maps_to_a_module():
    from gridos.api.app import app
    for r in app.routes:
        path = getattr(r, "path", "")
        if path.startswith("/api/v4/"):
            assert module_for_path(path) != "core", f"{path} is not gated"
    assert module_for_path("/traces/cascade") == "cascade_guard" and module_for_path("/health") == "core"
    assert module_for_path("/api/v4/dlr/rate") == "dlr" and module_for_path("/api/v4/dlrx") == "core"     # prefix match is path-segment aware
    assert all(m in ALL_MODULES for _, m in ROUTE_MODULES)


def test_main_app_gate_blocks_legacy_trace_when_enforced(monkeypatch):
    from gridos.api import app as appmod
    appmod.LICENSE.mode, appmod.LICENSE._claims = "enforced", None
    appmod.LICENSE.token = None
    try:
        c = TestClient(appmod.app)
        assert c.get("/traces/cascade").status_code == 403 and c.get("/health").status_code == 200
    finally:
        appmod.LICENSE.mode = "sandbox"
    assert TestClient(appmod.app).get("/traces/cascade").status_code == 200


def test_unlicensed_workers_are_never_constructed():
    import threading
    built, stopped = [], []

    class W:
        def __init__(self, name):
            built.append(name); self.t = threading.Thread(target=lambda: None); self.name = name

        def stop(self):
            stopped.append(self.name)

    m = mgr("DISCOM_UTILITY")
    reg = L.WorkerRegistry(m)
    for mod in ("dtr_health", "dlr", "pmu_wams", "derms_vpp"):
        reg.register(mod, lambda mod=mod: W(mod))
    out = reg.reconcile()
    assert out["started"] == ["dtr_health"] and built == ["dtr_health"] and set(reg.running) == {"dtr_health"}     # others never even instantiated
    assert reg.reconcile() == {"started": [], "stopped": []}
    reg.mgr = mgr("TRANSMISSION_ISO")                                               # licence swapped: tear down + bring up
    out = reg.reconcile()
    assert out["stopped"] == ["dtr_health"] and set(out["started"]) == {"dlr", "pmu_wams"} and stopped == ["dtr_health"]
