"""Shared-savings billing (measurement and verification) and prosumer settlement (design note, Layer 5).

Shared savings: the fee is a share of VERIFIED savings, never of a claimed one. Baseline = regression of the (loss or consumption) series on its drivers
over the baseline period; savings = baseline model evaluated on the reporting-period drivers minus the measured value (IPMVP Option C style).
Uncertainty of the total saving over m reporting periods from a baseline of n periods (ASHRAE Guideline 14 form): U = t * RMSE * sqrt(m * (1 + 2/n)),
and the fee is charged on max(savings - U, 0): a saving that is inside the noise earns nothing. A cap and the share are contract parameters.
Prosumer settlement: hourly import/export with a time-of-use import tariff and an export credit; modes ``net_billing`` (export valued at the export
credit) and ``net_metering`` (export offsets import kWh within the billing period, remainder credited at the export credit). Decimal throughout,
to the paisa, and the bill is reproducible from the hourly inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal

import numpy as np

T90 = {5: 2.015, 10: 1.812, 20: 1.725, 30: 1.697, 60: 1.671, 120: 1.658, 1000: 1.645}


def _t(df: int) -> float:
    for k in sorted(T90):
        if df <= k:
            return T90[k]
    return 1.645


def measure_and_verify(X_base: np.ndarray, y_base: np.ndarray, X_rep: np.ndarray, y_rep: np.ndarray, tariff_per_unit: float, share: float = 0.15, cap: float | None = None) -> dict:
    """X_* include the intercept column. y = quantity to reduce (kWh of loss per period)."""
    n, p = X_base.shape
    beta, *_ = np.linalg.lstsq(X_base, y_base, rcond=None)
    res = y_base - X_base @ beta
    rmse = math.sqrt(float(res @ res) / max(n - p, 1))
    adj = X_rep @ beta
    m = len(y_rep)
    saving = float(adj.sum() - y_rep.sum())
    u = _t(max(n - p, 1)) * rmse * math.sqrt(m * (1 + 2.0 / n))
    payable = max(saving - u, 0.0)
    fee = payable * tariff_per_unit * share
    if cap is not None:
        fee = min(fee, cap)
    return {"baseline_rmse": rmse, "cv_rmse_pct": 100 * rmse / max(float(np.mean(y_base)), 1e-9), "saving_units": saving, "uncertainty_units": u, "payable_units": payable,
            "fee": fee, "significant": saving > u}


@dataclass
class Tariff:
    import_peak: Decimal = Decimal("9.00")
    import_off: Decimal = Decimal("5.50")
    peak_hours: tuple = tuple(range(18, 23))
    export_credit: Decimal = Decimal("3.50")
    fixed_monthly: Decimal = Decimal("120.00")


def _q(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)


def prosumer_bill(import_kwh: list[float], export_kwh: list[float], tariff: Tariff, mode: str = "net_billing", start_hour: int = 0) -> dict:
    if len(import_kwh) != len(export_kwh):
        raise ValueError("series length mismatch")
    if mode not in ("net_billing", "net_metering"):
        raise ValueError("mode")
    imp_cost = Decimal(0); exp_kwh = Decimal(0); imp_kwh = Decimal(0)
    for i, (a, b) in enumerate(zip(import_kwh, export_kwh)):
        a, b = Decimal(str(a)), Decimal(str(b))
        price = tariff.import_peak if ((start_hour + i) % 24) in tariff.peak_hours else tariff.import_off
        if mode == "net_billing":
            imp_cost += a * price; exp_kwh += b; imp_kwh += a
        else:
            imp_cost += a * price; exp_kwh += b; imp_kwh += a
    if mode == "net_billing":
        credit = exp_kwh * tariff.export_credit
        energy = imp_cost - credit
    else:
        offset_kwh = min(exp_kwh, imp_kwh)
        avg_price = imp_cost / imp_kwh if imp_kwh > 0 else Decimal(0)
        energy = imp_cost - offset_kwh * avg_price - (exp_kwh - offset_kwh) * tariff.export_credit
    total = energy + tariff.fixed_monthly
    return {"import_kwh": float(imp_kwh), "export_kwh": float(exp_kwh), "energy_charge": _q(energy), "fixed": _q(tariff.fixed_monthly), "total": _q(total), "mode": mode}
