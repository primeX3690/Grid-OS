"""FastAPI glue for the licence gate (kept in the api package: the engine itself never imports a web framework)."""
from __future__ import annotations

from gridos.licensing.manager import LicenseManager, LicenseScopeError
from .auth import EditionAccess


def install(app, mgr: LicenseManager, configured_edition: str | None = None) -> None:
    """Attach the gate to a FastAPI app: 403 ``LicenseScopeError`` for any route belonging to an unlicensed module, plus ``/api/license``."""
    from fastapi.responses import JSONResponse
    access = EditionAccess(mgr, configured_edition)

    @app.middleware("http")
    async def license_gate(request, call_next):
        try:
            access.require(request.url.path)
        except LicenseScopeError as e:
            return JSONResponse({"error": "LicenseScopeError", "module": e.module, "edition": e.edition, "detail": e.reason}, status_code=403)
        return await call_next(request)

    @app.get("/api/license", tags=["license"])
    def _license():
        return {**mgr.describe(), **access.describe()}

    app.state.license = mgr
    app.state.edition_access = access
