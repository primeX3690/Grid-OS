"""CLI scenarios of round 13: robustness, billing, prepaid metering, Monte Carlo at scale. ``gridos run safe-mode|multi-tariff|prepaid-meter|mc-1000``."""
from __future__ import annotations

import datetime as dt
import time
from decimal import Decimal

import numpy as np


def summary(name: str) -> dict:
    return {"safe-mode": _safe_mode, "multi-tariff": _multi_tariff, "prepaid-meter": _prepaid, "mc-1000": _mc_1000}[name]()


def _safe_mode() -> dict:
    from .safe_mode_demo import summary as s
    return s()


def _multi_tariff() -> dict:
    from gridos.l3_packets.clearing import FxTable
    from gridos.l5_intel.tariffs import ILLUSTRATIVE_PLANS, bill, convert
    rng = np.random.default_rng(5)
    start = dt.datetime(2026, 7, 1)                                    # a July month: summer peak applies in the Gulf plans
    hrs = np.arange(30 * 24)
    shape = 0.4 + 0.5 * np.exp(-((hrs % 24 - 19) ** 2) / 8) + 0.25 * np.exp(-((hrs % 24 - 8) ** 2) / 6)
    kwh = list(np.round(shape * rng.uniform(0.9, 1.1, len(hrs)), 3))
    exp = [0.0] * len(kwh)
    fx = FxTable(); fx.set("USD", "INR", "90.0"); fx.set("USD", "EUR", "0.92"); fx.set("USD", "BDT", "120.0")         # illustrative rates supplied for the demo only
    out = {}
    for k, plan in ILLUSTRATIVE_PLANS.items():
        inv = bill(plan, kwh, exp, start)
        out[k] = {"currency": inv["currency"], "total": str(inv["total"]), "lines": len(inv["lines"]), "adds_up": inv["total"] == sum((v for _, v in inv["lines"]), Decimal(0)),
                  "total_in_USD": str(convert(inv["total"], inv["currency"], "USD", fx)) if inv["currency"] != "USD" else str(inv["total"]), "plan_verified": plan.verified}
    refused = None
    try:
        convert(Decimal(1), "SAR", "BDT", FxTable())
    except Exception as e:
        refused = str(e)[:70]
    return {"same_consumption_month": out, "fx_pair_without_rate_refused": refused, "note": "tariffs, taxes and FX rates are ILLUSTRATIVE placeholders; the engine, rounding and validation are what is demonstrated"}


def _prepaid() -> dict:
    from gridos.l5_intel.prepaid import PrepaidConfig, PrepaidMeter, make_token
    from gridos.l5_intel.tariffs import ILLUSTRATIVE_PLANS
    plan = ILLUSTRATIVE_PLANS["INDIA"]; key = b"demo-vendor-key"; rng = np.random.default_rng(2)
    res = {}
    for label, cfg in (("household", PrepaidConfig()), ("hospital_protected", PrepaidConfig(protected=True))):
        m = PrepaidMeter("M-1", plan, key, cfg)
        t0 = dt.datetime(2026, 3, 1); seq = 0
        for day in range(60):
            for h in range(24):
                ts = t0 + dt.timedelta(days=day, hours=h)
                kwh = float(max(0.0, (0.3 + 0.7 * (18 <= h < 23)) * rng.uniform(0.8, 1.2)) * (4 if label == "hospital_protected" else 1))
                m.consume(ts, 0.0 if m.relay_open else kwh)                                             # a disconnected house draws nothing
                if day in (0, 20, 45) and h == 9:                                                       # three top-ups; the household one is too small to last
                    seq += 1; m.redeem(ts, make_token(key, "M-1", Decimal("300") if label == "household" else Decimal("1000"), seq, "INR"))
        codes = [e[1] for e in m.events]
        res[label] = {"events": {c: codes.count(c) for c in sorted(set(codes))}, "final_balance": str(m.balance), "state": m.state.value, "ledger_balance_ok": m.ledger_balance_ok,
                      "uplink_bytes": m.uplink_bytes(), "bytes_if_every_hour_was_sent": 60 * 24 * 40}
    m = PrepaidMeter("M-9", plan, key); ts = dt.datetime(2026, 3, 1, 10)
    tok = make_token(key, "M-9", Decimal("100"), 1, "INR"); m.redeem(ts, tok); refusals = {}
    for nm, t in (("replay", tok), ("forged", tok[:-1] + ("0" if tok[-1] != "0" else "1")), ("other_meter", make_token(key, "M-OTHER", Decimal("100"), 2, "INR"))):
        try:
            m.redeem(ts, t); refusals[nm] = "ACCEPTED"
        except Exception as e:
            refusals[nm] = "refused"
    return {**res, "token_attacks": refusals, "note": "STS-LIKE tokens, not IEC 62055-41; balance engine runs on the meter, offline; protected accounts are never disconnected"}


def _mc_1000() -> dict:
    from dataclasses import replace

    from .montecarlo import MCConfig, run
    out, bad, t0 = {}, 0, time.perf_counter()
    for label, cfg in (("moderate", MCConfig(n=1000, t_end_s=600)), ("low_inertia_stress", replace(MCConfig(n=1000, t_end_s=600), h_s=2.0, headroom_pu=0.10, cloud_depth_pu=0.12, unit_trip_pu=0.07))):
        for storage in (0.0, 0.06):
            try:
                r = run(replace(cfg, bess_mw_pu=storage))
                nad = r.pop("_nadir")
                finite = bool(np.all(np.isfinite(nad))) and all(np.isfinite(v) for v in r["nadir_hz"].values())
                bad += 0 if finite else 1
                out[f"{label}_{'with' if storage else 'no'}_storage"] = {"shocks": r["n"], "all_results_finite": finite, "nadir_p5_hz": round(r["nadir_hz"]["p5"], 2), "worst_nadir_hz": round(r["nadir_hz"]["worst"], 2),
                                                                       "p_below_ufls": r["p_below_ufls"], "p_below_47_5": r["p_below_47_5"]}
            except Exception as e:                                          # a crash is the finding
                bad += 1; out[f"{label}_{storage}"] = {"crashed": f"{type(e).__name__}: {e}"}
    wall = time.perf_counter() - t0
    return {"shocks_per_case": 1000, "cases": out, "crashed_or_non_finite_cases": bad, "wall_s": round(wall, 1), "ms_per_shock_600s_simulated": round(wall / 4000 * 1e3, 2),
            "note": "random solar/wind/trip shocks drawn from the stated distributions; a distribution for those inputs, not a forecast for a real grid"}
