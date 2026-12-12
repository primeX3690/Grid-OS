"""REST API (FastAPI) + dashboard — control-plane surface for operators and integrations."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse

from gridos import __version__
from gridos.config import deployment_operation_mode, operation_status
from gridos.regionconf import load_region_config
from gridos.l1_twin.powerflow import Network, ac_power_flow, loadability_margin, n_minus_1, summarize
from gridos.l5_intel.compliance import GRID_CODES
from gridos.l5_intel.forecast import evaluate_models, evaluate_region
from gridos.l5_intel.regions import REGIONS
from gridos.l5_intel.sandbox import compare_codes
from gridos.sim import scenarios as S
from gridos.sim.cli import SCENARIOS, _summary
from gridos.sim.scale import benchmark
from gridos.sim import demo_data as DD
from gridos.sim.acts import ACT_SCRIPT

@asynccontextmanager
async def pilot_lifespan(application):
    application.state.pilot_sources = []
    tasks = []
    if path := os.environ.get("GRIDOS_PILOT_CONFIG"):
        from gridos.pilot import load_sources
        if OPERATION_MODE != "SHADOW_READONLY":
            raise RuntimeError("Pilot acquisition requires SHADOW_READONLY")
        scopes = set(application.state.edition_access.describe()["modules"])
        sources = load_sources(path, scopes)
        if any(not s.replay for s in sources) and os.environ.get("GRIDOS_AUTH") != "strict":
            raise RuntimeError("Set GRIDOS_AUTH=strict to serve live pilot telemetry")
        application.state.pilot_sources = sources
        access = application.state.edition_access
        tasks = [asyncio.create_task(source.run(access.allows_module)) for source in sources]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title="GRID-OS", version=__version__, lifespan=pilot_lifespan,
              description="National Energy Operating System — simulation & control API + dashboard")
from . import v2 as _v2  # noqa: E402

app.include_router(_v2.router)
from . import ledger_api as _ledger
app.include_router(_ledger.router)
_v2.bootstrap_admin()
from gridos.licensing import LicenseManager as _LM  # noqa: E402
from .license_gate import install as _install_license  # noqa: E402
from . import modules_api as _modules  # noqa: E402
from . import edition_api as _edition  # noqa: E402

LICENSE = _LM.from_env()
app.include_router(_modules.router)
app.include_router(_edition.router)
_install_license(app, LICENSE, load_region_config(path=os.environ.get("GRIDOS_REGION_CONFIG")).edition)
OPERATION_MODE = deployment_operation_mode()

_OPEN = ("/", "/health", "/api/v2/login", "/docs", "/openapi.json", "/redoc")


@app.middleware("http")
async def strict_auth(request, call_next):
    """GRIDOS_AUTH=strict puts every legacy endpoint behind the viewer role (v0.6 endpoints are open by default)."""
    import os
    from fastapi.responses import JSONResponse
    if (os.environ.get("GRIDOS_AUTH", "") == "strict" and request.url.path not in _OPEN
            and request.url.path != "/ui" and not request.url.path.startswith(("/ui/", "/api/v2/"))):
        try:
            _v2._claims(request.headers.get("authorization"))
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, status_code=e.status_code, headers=e.headers)
    return await call_next(request)


@app.middleware("http")
async def operation_banner(request, call_next):
    response = await call_next(request)
    response.headers["X-GridOS-Operation-Mode"] = OPERATION_MODE
    response.headers["X-GridOS-Operation-Banner"] = operation_status(OPERATION_MODE)["operation_banner"]
    return response


def dec(a, n: int = 500) -> list:
    a = np.asarray(a, dtype=float)
    if len(a) > n:
        a = a[np.linspace(0, len(a) - 1, n).astype(int)]
    return [round(float(x), 4) for x in a]


@app.get("/", include_in_schema=False)
def dashboard():
    if not app.state.edition_access.describe()["full_workbench"]:
        return RedirectResponse("/ui/")
    return FileResponse(Path(__file__).parent / "static" / "dashboard.html")


_UI_DIR = Path(__file__).parent / "static" / "app"
if (_UI_DIR / "index.html").exists():                       # React/TypeScript dashboard (ui/, `npm run build`); the single-file dashboard at "/" stays as the fallback
    from fastapi.staticfiles import StaticFiles
    app.mount("/ui", StaticFiles(directory=_UI_DIR, html=True), name="ui")


@app.get("/health")
def health():
    from gridos.l2_mesh.pqc import default_kem
    kem = default_kem()
    return {"status": "ok", "version": __version__, "kem": kem.name, "pqc_active": kem.pqc_active,
            **operation_status(OPERATION_MODE), "edition_profile": app.state.edition_access.describe()}


@app.get("/regions")
def regions():
    return {c: {"name": r.name, "f_nom": r.f_nom, "peak_mw": r.peak_mw} for c, r in REGIONS.items()}


@app.get("/grid-codes")
def grid_codes():
    return {k: {**vars(v), "normal_band_hz": list(v.normal_band_hz)} for k, v in GRID_CODES.items()}


@app.get("/forecast/{region}")
def forecast(region: str, models: str = ""):
    if region not in REGIONS:
        raise HTTPException(404, "unknown region")
    if models:
        return evaluate_models(REGIONS[region], tuple(models.split(",")))
    return vars(evaluate_region(REGIONS[region]))


@app.post("/simulate/{scenario}")
def simulate(scenario: str):
    if scenario not in SCENARIOS:
        raise HTTPException(404, f"scenario must be one of {SCENARIOS}")
    return _summary(scenario)


@lru_cache(maxsize=1)
def _inertia():
    off, on = S.synthetic_inertia(False), S.synthetic_inertia(True)
    return {"t": dec(off["t"]), "f_off": dec(off["f"]), "f_on": dec(on["f"]), "bat_on": dec(on["p_bat"]),
            "nadir_off": off["nadir_hz"], "nadir_on": on["nadir_hz"], "rocof_off": off["max_rocof"],
            "rocof_on": on["max_rocof"], "lost_mw": off["lost_mw"]}


@app.get("/traces/synthetic-inertia")
def t_inertia():
    return _inertia()


@lru_cache(maxsize=1)
def _bs():
    r = S.black_start()["report"]
    tr = r.trace
    return {"t": dec(tr["t"]), "f": dec(tr["f"]), "load": dec(tr["load"]), "events": r.events,
            "completed": r.completed, "duration_s": r.duration_s}


@app.get("/traces/black-start")
def t_bs():
    return _bs()


@lru_cache(maxsize=1)
def _xb():
    x = S.cross_border(); res = x["result"]
    return {"areas": {n: {"f_nom": a.f_nom, "import_mw": round(a.tie_import_mw, 1)} for n, a in x["twin"].areas.items()},
            "routes": [{"path": a.path, "sent": round(a.sent_mw, 1), "delivered": round(a.delivered_mw, 1)} for a in res.allocations],
            "loss_mw": round(res.loss_mw, 1), "avoided_t": round(x["carbon"].total_avoided_t, 1),
            "carbon_txs_on_ledger": x["carbon_txs_on_every_ledger"], "chain_ok": x["carbon"].verify_chain()}


@app.get("/traces/cross-border")
def t_xb():
    return _xb()


@lru_cache(maxsize=1)
def _cy():
    r = S.cyber_attack()
    return {"liar": r["liar"], "forger": r["forger"], "killed": r["killed"], "detected_at_s": r["detected_at_s"],
            "wrongly_quarantined": r["wrongly_quarantined"], "connectivity": r["connectivity"], "stats": r["stats"],
            "partition": S.mesh_partition_recovery()}


@app.get("/traces/cyber-attack")
def t_cy():
    return _cy()


@lru_cache(maxsize=1)
def _nd():
    r = S.network_down()
    return {"t": dec(r["t"]), "f": dec(r["f"]), "nadir": r["nadir_hz"], "final": r["f_final_hz"],
            "events": r["autonomous_events"], "ufls": r["ufls_events"], "blackout_avoided": r["blackout_avoided"]}


@app.get("/traces/network-down")
def t_nd():
    return _nd()


@lru_cache(maxsize=8)
def _pf(case: str):
    net = Network.from_json(case).with_derived_ratings(1.25)     # bundled cases have placeholder ratings
    r = ac_power_flow(net)
    n1 = n_minus_1(net, r)
    return {**summarize(net, r), "vm": dec(r.vm, 400), "loading": [None if not np.isfinite(x) else round(float(x), 1) for x in r.loading_pct][:400],
            "n_minus_1": {s: sum(x["status"] == s for x in n1) for s in ("secure", "violation", "islanding", "diverged")},
            "margin": loadability_margin(net)}


@app.get("/powerflow/{case}")
def powerflow(case: str):
    if case not in ("ieee14", "ieee30", "ieee118", "ieee300"):
        raise HTTPException(404, "case must be ieee14|ieee30|ieee118|ieee300")
    return _pf(case)


@app.get("/scale/benchmark")
def scale(n: int = 200_000):
    if not 1_000 <= n <= 2_000_000:
        raise HTTPException(400, "n must be 1e3..2e6 for the API (use the CLI for larger)")
    return benchmark(n, 1000, steps=3)


@lru_cache(maxsize=1)
def _coupled():
    import numpy as np
    def pack(r):
        return {"t": dec(r["t"]), "f0": dec(r["f:Z0"]), "f1": dec(r["f:Z1"]), "loading": dec(np.nan_to_num(r["max_loading"])),
                "tie": dec(r["tie_flow"]), "pf_boundary": dec(np.nan_to_num(r["pf_boundary_flow"])), "events": r["events"],
                "lost_load_mw": r["lost_load_mw"], "energized": r.get("energized")}
    return {"secure": pack(S.coupled_contingency(1.5, 0.5)), "stressed": pack(S.coupled_contingency(1.08, 1.5))}


@app.get("/traces/coupled")
def t_coupled():
    return _coupled()


@app.get("/comms")
def comms():
    from gridos.sim.comms import aggregate_under_loss, lossy_poll
    return {"poll": lossy_poll(2000, 0.1, 0.05), "aggregate": aggregate_under_loss(200_000, 200)}


@app.get("/sandbox/compare")
def sandbox():
    return compare_codes(duration_s=30)


# ---- 6-act demo: one endpoint per dashboard panel (same data the video renderer uses) ----------------------
@app.get("/demo/script")
def demo_script():
    return {"acts": ACT_SCRIPT, "video": Path(_video_path()).exists()}


def _video_path() -> str:
    import os
    return os.environ.get("GRIDOS_VIDEO", str(Path.cwd() / "outputs" / "gridos_demo.mp4"))


@app.get("/demo/video", include_in_schema=False)
def demo_video():
    p = _video_path()
    if not Path(p).exists():
        raise HTTPException(404, "render it first: gridos render")
    return FileResponse(p, media_type="video/mp4")


@app.get("/traces/ops")
def tr_ops():
    return DD.ops()


@app.get("/traces/cosim")
def tr_cosim():
    return DD.cosim()


@app.get("/traces/cascade")
def tr_cascade():
    return DD.cascade()


@app.get("/traces/guard")
def tr_guard():
    return DD.guard()


@app.get("/traces/voltage-hvdc")
def tr_vh():
    return DD.voltage_hvdc()


@app.get("/traces/replay")
def tr_replay():
    return DD.replay()


@app.get("/traces/hvdc")
def tr_hvdc():
    return DD.hvdc()


@app.get("/traces/protection")
def tr_prot():
    return DD.protection()


@app.get("/traces/adequacy")
def tr_adeq():
    return DD.adequacy()
