from __future__ import annotations

import math

import numpy as np

from gridos import nominal
from gridos.l1_twin import freq_aggregate as FA
from gridos.l5_intel import gridcode_yaml as gcy
from gridos.l5_intel.regional_pack import load_pack

from .profile import CountryProfile
from .tables import read_table


def fault_level_to_xpu(sc_mva: float, base_mva: float) -> float:
    """Thevenin reactance (pu on base_mva) that reproduces a stated short-circuit level: X = S_base / S_sc (resistance neglected)."""
    if sc_mva <= 0:
        raise ValueError("short-circuit level must be > 0")
    return base_mva / sc_mva


def fault_current_ka(sc_mva: float, kv_ll: float) -> float:
    return sc_mva / (math.sqrt(3.0) * kv_ll)


def run(p: CountryProfile) -> dict:
    """Calibrate the aggregate frequency model (inertia H, headroom, damping, governor lag) to a recorded disturbance and convert stated fault levels to Thevenin reactances."""
    rep = {"step": "tune-physics", "errors": [], "warnings": []}
    ph = p.get("physics") or {}
    pack = load_pack(p.pack)
    gc = pack["_grid_code"]
    nominal.set_active(float(pack["f_nom_hz"]), float(pack.get("base_mva", gc.base_mva)))
    rep["f_nom_hz"], rep["base_mva"] = nominal.nominal_frequency(), nominal.base_mva()
    faults = []
    for fl in ph.get("fault_levels", []):
        try:
            faults.append({"bus": fl["bus"], "sc_mva": fl["sc_mva"], "x_pu": fault_level_to_xpu(float(fl["sc_mva"]), rep["base_mva"]),
                           "i_ka": fault_current_ka(float(fl["sc_mva"]), float(fl.get("kv", 0)) or float("nan")) if fl.get("kv") else None})
        except (KeyError, ValueError) as e:
            rep["errors"].append(f"fault level {fl}: {e}")
    rep["fault_levels"] = faults
    ev = ph.get("freq_event_csv")
    if not ev:
        rep["warnings"].append("no freq_event_csv: inertia not calibrated (using nothing)")
        rep["ok"] = not rep["errors"]
        return rep
    try:
        t = read_table(p.path(ev))
        tt, ff = np.asarray(t["t"], float), np.asarray(t["f"], float)
        if len(tt) < 20 or np.any(np.diff(tt) <= 0):
            raise ValueError("need >= 20 samples with strictly increasing t")
        s_mw = float(ph["s_mw"]); loss = float(ph["loss_mw"])
        p0 = FA.AggregateParams(f0=nominal.nominal_frequency(), s_mw=s_mw, h_s=float(ph.get("h_guess_s", 4.0)), headroom_mw=float(ph.get("headroom_guess_mw", 0.1 * s_mw)),
                                damping_mw_per_hz=float(ph.get("damping_guess_mw_per_hz", 0.01 * s_mw)))
        fit = FA.fit(p0, tt, ff, loss)
    except (KeyError, ValueError, OSError) as e:
        rep["errors"].append(f"physics calibration failed: {e}")
        rep["ok"] = False
        return rep
    pf = fit["params"] if isinstance(fit, dict) and "params" in fit else fit
    rep["fit"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in (fit.items() if isinstance(fit, dict) else [])
                  if k in ("rmse_before", "rmse_after", "se")} if isinstance(fit, dict) else {}
    rep["params"] = {k: float(getattr(pf, k)) for k in ("h_s", "headroom_mw", "damping_mw_per_hz", "tau_g_s")}
    after, before = rep["fit"].get("rmse_after"), rep["fit"].get("rmse_before")
    if after is not None and after > 0.05:
        rep["warnings"].append(f"RMSE after fit {after:.3f} Hz is large: the aggregate model may be missing UFLS/HVDC/event detail")
    rep["ok"] = not rep["errors"]
    return rep
