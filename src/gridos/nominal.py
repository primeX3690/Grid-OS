"""Single source of truth for nominal frequency, angular speed and base MVA. Nothing in the code base hard-codes 50 or 60 Hz: everything asks here, and this module
answers from the ACTIVE region (``configs/region.yaml`` / ``GRIDOS_REGION`` / a regional profile pack / ``set_active``). Lookup is lazy, cached and cheap."""
from __future__ import annotations

import math
import threading

_lock = threading.Lock()
_override: dict = {}
_cache: dict = {}
DEFAULT_BASE_MVA = 100.0


def set_active(f_nom: float | None = None, base_mva: float | None = None) -> None:
    """Pin the active values (done by ``regionconf.activate`` and the onboarding pipeline)."""
    with _lock:
        if f_nom is not None:
            if not 40.0 <= float(f_nom) <= 70.0:
                raise ValueError(f"nominal frequency {f_nom} Hz is outside 40-70 Hz")
            _override["f"] = float(f_nom)
        if base_mva is not None:
            if float(base_mva) <= 0:
                raise ValueError("base_mva must be > 0")
            _override["s"] = float(base_mva)


def reset() -> None:
    with _lock:
        _override.clear()
        _cache.clear()


def _from_region() -> tuple[float, float]:
    if "region" not in _cache:
        try:
            from .regionconf import load_region_config, region_extras
            cfg = load_region_config()
            _cache["region"] = (cfg.f_nom, float(region_extras().get("base_mva", DEFAULT_BASE_MVA)))
        except Exception:                                    # unreadable config must not take the grid model down: fall back to the documented default
            _cache["region"] = (50.0, DEFAULT_BASE_MVA)
    return _cache["region"]


def nominal_frequency() -> float:
    return _override["f"] if "f" in _override else _from_region()[0]


def omega(f_hz: float | None = None) -> float:
    return 2.0 * math.pi * (nominal_frequency() if f_hz is None else f_hz)


def base_mva() -> float:
    return _override["s"] if "s" in _override else _from_region()[1]
