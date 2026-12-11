from __future__ import annotations

import os

from gridos import nominal
from gridos.l5_intel import gridcode_yaml as gcy
from gridos.l5_intel.regional_pack import load_pack

from .profile import CountryProfile


def run(p: CountryProfile) -> dict:
    """Verify the utility's breaker/relay settings and UFLS scheme against the declarative grid-code YAML (curves, grading margin, clearing limit, UFLS stages)."""
    rep = {"step": "sync-protection", "errors": [], "warnings": []}
    pack = load_pack(p.pack)
    gc_path = p.get("grid_code_file")
    gc = gcy.load(p.path(gc_path)) if gc_path else pack["_grid_code"]
    if gc.f_nom_hz != float(pack["f_nom_hz"]):
        rep["errors"].append(f"grid code {gc.code_id} is {gc.f_nom_hz} Hz but pack {p.pack} is {pack['f_nom_hz']} Hz")
    if not gc.verified:
        rep["warnings"].append(f"grid code {gc.code_id} v{gc.version} is marked verified: false (illustrative) - replace with the approved national values before sign-off")
    prot = p.get("protection") or {}
    res = gcy.check_relays(gc, prot.get("relays", []), {k: float(v) for k, v in (prot.get("faults") or {}).items()})
    rep["relay_rows"] = res["rows"]
    rep["errors"] += res["findings"]
    if "ufls_configured" in prot:
        rep["errors"] += gcy.ufls_check(gc, [(float(a), float(b)) for a, b in prot["ufls_configured"]])
    rep["grid_code"] = {"id": gc.code_id, "version": gc.version, "family": gc.family, "verified": gc.verified}
    rep["ok"] = not rep["errors"]
    return rep
