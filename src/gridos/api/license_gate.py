"""FastAPI glue for the licence gate (kept in the api package: the engine itself never imports a web framework)."""
from __future__ import annotations

from gridos.licensing.editions import CORE, module_for_path
from gridos.licensing.manager import LicenseManager, LicenseScopeError


def install(app, mgr: LicenseManager) -> None:
    """Attach the gate to a FastAPI app: 403 ``LicenseScopeError`` for any route belonging to an unlicensed module, plus ``/api/license``."""
    from fastapi.responses import JSONResponse

    @app.middleware("http")
    async def license_gate(request, call_next):
        module = module_for_path(request.url.path)
        if module != CORE:
            try:
                mgr.require(module)
            except LicenseScopeError as e:
                return JSONResponse({"error": "LicenseScopeError", "module": e.module, "edition": e.edition, "detail": e.reason}, status_code=403)
        return await call_next(request)

    @app.get("/api/license", tags=["license"])
    def _license():
        return mgr.describe()

    app.state.license = mgr
