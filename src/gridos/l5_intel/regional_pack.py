"""Region packs (``configs/regions/<ID>.yaml``): US_NA, EU_ENTSOE, MENA_GCC (50 Hz), MENA_GCC_60, IN_ASIA_AFRICA. A pack pins nominal frequency and base MVA (``nominal``), points at a
declarative grid code and carries design ambient; ``activate_pack`` cross-checks all three agree so a 60 Hz code can never be paired with a 50 Hz preset."""
from __future__ import annotations

from pathlib import Path

from gridos import nominal
from gridos.l5_intel import gridcode_yaml as gc

import os as _os

CONFIGS = Path(_os.environ.get("GRIDOS_CONFIGS") or Path(__file__).resolve().parents[3] / "configs")      # set GRIDOS_CONFIGS for an installed wheel / container
PACKS = ("US_NA", "EU_ENTSOE", "MENA_GCC", "MENA_GCC_60", "IN_ASIA_AFRICA")


class PackError(ValueError):
    pass


def load_pack(pack_id: str, configs_dir: Path | None = None) -> dict:
    import yaml
    base = Path(configs_dir) if configs_dir else CONFIGS
    p = base / "regions" / f"{pack_id}.yaml"
    if not p.exists():
        raise PackError(f"region pack {pack_id!r} not found (known: {', '.join(PACKS)})")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    for k in ("id", "region_preset", "f_nom_hz", "grid_code_file"):
        if k not in d:
            raise PackError(f"{p.name}: missing {k}")
    d["_grid_code"] = gc.load(str(base / d["grid_code_file"]))
    return d


def activate_pack(pack_id: str, configs_dir: Path | None = None) -> dict:
    from gridos.regionconf import PRESETS, build
    d = load_pack(pack_id, configs_dir)
    code: gc.GridCodeProfile = d["_grid_code"]
    cfg = build(d["region_preset"])
    f = float(d["f_nom_hz"])
    if not (f == code.f_nom_hz == cfg.f_nom):
        raise PackError(f"{pack_id}: frequency mismatch pack={f} grid_code={code.f_nom_hz} preset={cfg.f_nom}")
    nominal.set_active(f, float(d.get("base_mva", code.base_mva)))
    return {"pack": pack_id, "f_nom_hz": f, "omega": nominal.omega(), "base_mva": nominal.base_mva(), "grid_code": code.code_id, "grid_code_verified": code.verified,
            "features": cfg.enabled, "ambient_design_c": d.get("ambient_design_c")}
