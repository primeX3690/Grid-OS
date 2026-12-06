"""Layer 5 — multi-currency, multi-tariff billing engine (time-of-use bands, demand charge, export credit, tax stack, FX).

Money is ``Decimal`` end to end. Every invoice line is rounded to the currency's minor unit (banker's rounding) and the total is the exact sum of the printed lines,
so an invoice re-adds to the paisa/fils/cent. A plan is validated before use: every (month, weekday/weekend, hour) must be covered by exactly one band: a gap or an overlap is
an error, never a silent default.
Conventions (stated, change the plan if a regulator differs): tax base ``energy`` = energy lines minus export credit; base ``all`` = energy + fixed + demand;
day type is weekday (Mon-Fri) or weekend; public holidays are not modelled; the minimum bill is tax-inclusive.
FX is never guessed: ``convert`` uses ``FxTable`` (pegs + a snapshot you load, with ``as_of``) and refuses a pair it has no rate for.
THE PRESET PLANS ARE ILLUSTRATIVE PLACEHOLDERS (``verified=False``), not any utility's published tariff and not current tax law: rates, bands and tax percentages are inputs to be
replaced from the tariff order / tax authority of the deployment.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal

CURRENCIES = {"USD": ("$", 2), "EUR": ("€", 2), "AED": ("AED", 2), "SAR": ("SAR", 2), "INR": ("₹", 2), "BDT": ("৳", 2), "NPR": ("NPR", 2)}
ALL_HOURS = tuple(range(24))
ALL_MONTHS = tuple(range(1, 13))


class TariffError(ValueError):
    pass


@dataclass(frozen=True)
class Band:
    name: str
    hours: tuple
    rate: Decimal                      # currency per kWh, before tax
    days: str = "all"                  # "all" | "weekday" | "weekend"
    months: tuple = ALL_MONTHS


@dataclass(frozen=True)
class Tax:
    name: str
    pct: Decimal
    base: str = "all"                  # "energy" | "all"


@dataclass(frozen=True)
class TariffPlan:
    name: str
    currency: str
    bands: tuple
    fixed_monthly: Decimal = Decimal(0)
    demand_per_kw: Decimal = Decimal(0)
    export_credit: Decimal = Decimal(0)
    taxes: tuple = ()
    min_bill: Decimal = Decimal(0)
    verified: bool = False
    note: str = ""


def _q(x: Decimal, ccy: str) -> Decimal:
    return x.quantize(Decimal(1).scaleb(-CURRENCIES[ccy][1]), rounding=ROUND_HALF_EVEN)


def validate_plan(p: TariffPlan) -> list:
    errs = []
    if p.currency not in CURRENCIES:
        errs.append(f"currency {p.currency!r} not supported ({sorted(CURRENCIES)})")
    for b in p.bands:
        if b.rate < 0:
            errs.append(f"band {b.name}: negative rate")
        if b.days not in ("all", "weekday", "weekend"):
            errs.append(f"band {b.name}: days must be all/weekday/weekend")
        if not set(b.hours) <= set(ALL_HOURS) or not set(b.months) <= set(ALL_MONTHS):
            errs.append(f"band {b.name}: hours must be 0-23 and months 1-12")
    if min(p.fixed_monthly, p.demand_per_kw, p.export_credit, p.min_bill) < 0:
        errs.append("fixed/demand/export credit/minimum bill must be >= 0")
    for t in p.taxes:
        if not (Decimal(0) <= t.pct <= Decimal(100)) or t.base not in ("energy", "all"):
            errs.append(f"tax {t.name}: pct 0-100 and base energy/all")
    if not errs:
        for m in ALL_MONTHS:
            for daytype in ("weekday", "weekend"):
                for h in ALL_HOURS:
                    n = sum(1 for b in p.bands if m in b.months and h in b.hours and b.days in ("all", daytype))
                    if n != 1:
                        errs.append(f"month {m} {daytype} hour {h}: {n} bands match (need exactly 1)")
                        return errs
    return errs


def _check(p: TariffPlan) -> None:
    e = validate_plan(p)
    if e:
        raise TariffError("; ".join(e))


def band_at(p: TariffPlan, ts: dt.datetime) -> Band:
    daytype = "weekday" if ts.weekday() < 5 else "weekend"
    for b in p.bands:
        if ts.month in b.months and ts.hour in b.hours and b.days in ("all", daytype):
            return b
    raise TariffError(f"no band for {ts}")


def rate_at(p: TariffPlan, ts: dt.datetime) -> Decimal:
    return band_at(p, ts).rate


def tax_factor(p: TariffPlan, line: str = "energy") -> Decimal:
    """1 + the percentages of the taxes that hit this kind of line: an 'energy' line is hit by every tax, a 'fixed'/'demand' line only by taxes with base 'all'."""
    return Decimal(1) + sum((t.pct for t in p.taxes if line == "energy" or t.base == "all"), Decimal(0)) / Decimal(100)


def marginal_price(p: TariffPlan, ts: dt.datetime) -> Decimal:
    """What one more kWh costs at ``ts`` including every tax that applies to energy (used by the prepaid meter)."""
    return rate_at(p, ts) * tax_factor(p, "energy")


def daily_fixed_charge(p: TariffPlan) -> Decimal:
    """Fixed monthly charge spread over 30 days, with the taxes that apply to every line."""
    return p.fixed_monthly / Decimal(30) * tax_factor(p, "fixed")


def bill(p: TariffPlan, import_kwh: list, export_kwh: list | None, start: dt.datetime, step_h: float = 1.0, peak_kw: float | None = None) -> dict:
    """Itemised invoice for one period. ``import_kwh``/``export_kwh``: energy per interval of ``step_h`` hours starting at ``start``."""
    _check(p)
    export_kwh = export_kwh if export_kwh is not None else [0.0] * len(import_kwh)
    if len(export_kwh) != len(import_kwh) or step_h <= 0:
        raise TariffError("series length mismatch or step_h <= 0")
    ccy = p.currency
    per_band: dict = {}
    imp = exp = Decimal(0)
    for i, (a, b) in enumerate(zip(import_kwh, export_kwh)):
        a, b = Decimal(str(a)), Decimal(str(b))
        if not a.is_finite() or not b.is_finite() or a < 0 or b < 0:
            raise TariffError(f"interval {i}: energy must be a non-negative finite number")
        band = band_at(p, start + dt.timedelta(hours=i * step_h))
        k = per_band.setdefault(band.name, [Decimal(0), Decimal(0), band.rate])
        k[0] += a; k[1] += a * band.rate
        imp += a; exp += b
    lines = [(f"energy {n} ({k[0]:.3f} kWh @ {k[2]})", _q(k[1], ccy)) for n, k in per_band.items()]
    if exp > 0 and p.export_credit > 0:
        lines.append((f"export credit ({exp:.3f} kWh @ {p.export_credit})", -_q(exp * p.export_credit, ccy)))
    energy_total = sum((v for _, v in lines), Decimal(0))
    if p.fixed_monthly:
        lines.append(("fixed charge", _q(p.fixed_monthly, ccy)))
    kw = Decimal(str(peak_kw)) if peak_kw is not None else Decimal(str(max(import_kwh, default=0.0))) / Decimal(str(step_h))
    if p.demand_per_kw:
        lines.append((f"demand charge ({kw:.2f} kW)", _q(kw * p.demand_per_kw, ccy)))
    other = sum((v for n, v in lines if n in ("fixed charge",) or n.startswith("demand")), Decimal(0))
    for t in p.taxes:
        base = energy_total if t.base == "energy" else energy_total + other
        lines.append((f"{t.name} {t.pct}%", _q(base * t.pct / Decimal(100), ccy)))
    total = sum((v for _, v in lines), Decimal(0))
    if total < p.min_bill:
        lines.append(("minimum bill adjustment", p.min_bill - total)); total = p.min_bill
    assert total == sum((v for _, v in lines), Decimal(0))
    return {"currency": ccy, "plan": p.name, "lines": lines, "total": total, "kwh_import": imp, "kwh_export": exp, "verified_plan": p.verified}


def convert(amount: Decimal, src: str, dst: str, fx) -> Decimal:
    """Convert with an explicit FxTable. A pair without a rate is an error (no default rate exists in this code)."""
    for c in (src, dst):
        if c not in CURRENCIES:
            raise TariffError(f"currency {c!r} not supported")
    try:
        r = fx.rate(src, dst)
    except Exception as e:
        raise TariffError(f"no FX rate for {src}->{dst}: load a snapshot or set one ({type(e).__name__})")
    if r is None:
        raise TariffError(f"no FX rate for {src}->{dst}: load a snapshot or set one")
    return _q(Decimal(amount) * r, dst)


def _rest(h: tuple) -> tuple:
    return tuple(x for x in ALL_HOURS if x not in h)


def _tou(name, ccy, off, peak, peak_hours, months_peak=ALL_MONTHS, taxes=(), fixed=0, demand=0, export=0, note="") -> TariffPlan:
    ph = tuple(peak_hours); mp = tuple(months_peak); mo = tuple(m for m in ALL_MONTHS if m not in mp)
    bands = [Band("peak", ph, Decimal(str(peak)), "weekday", mp), Band("off-peak", _rest(ph), Decimal(str(off)), "weekday", mp), Band("weekend", ALL_HOURS, Decimal(str(off)), "weekend", mp)]
    if mo:
        bands.append(Band("standard", ALL_HOURS, Decimal(str(off)), "all", mo))
    return TariffPlan(name, ccy, tuple(bands), Decimal(str(fixed)), Decimal(str(demand)), Decimal(str(export)), tuple(taxes), verified=False,
                      note="ILLUSTRATIVE placeholder, not a published tariff or current tax law. " + note)


ILLUSTRATIVE_PLANS = {
    "USA": _tou("US residential ToU (placeholder)", "USD", 0.12, 0.28, range(16, 22), fixed=10, export=0.05, note="sales tax varies by state: set it"),
    "EU": _tou("EU household ToU (placeholder)", "EUR", 0.20, 0.34, range(17, 21), taxes=[Tax("VAT (example 19 %)", Decimal(19), "all")], fixed=8, export=0.08, note="VAT differs per country"),
    "INDIA": _tou("India domestic ToU (placeholder)", "INR", 6.0, 9.5, range(18, 23), taxes=[Tax("electricity duty (example 5 %)", Decimal(5), "energy")], fixed=120, export=3.5, note="duty and tariff are state specific"),
    "UAE": _tou("UAE ToU (placeholder)", "AED", 0.30, 0.38, range(12, 18), months_peak=range(6, 10), taxes=[Tax("VAT (example 5 %)", Decimal(5), "all")], fixed=10, note="summer peak"),
    "KSA": _tou("KSA ToU (placeholder)", "SAR", 0.18, 0.30, range(12, 18), months_peak=range(5, 10), taxes=[Tax("VAT (example 15 %)", Decimal(15), "all")], fixed=10, note="summer peak"),
    "NEPAL": _tou("Nepal domestic ToU (placeholder)", "NPR", 8.0, 11.0, range(18, 22), fixed=100, note=""),
    "BANGLADESH": _tou("Bangladesh domestic ToU (placeholder)", "BDT", 7.0, 10.0, range(17, 23), taxes=[Tax("VAT (example 5 %)", Decimal(5), "all")], fixed=40, note=""),
}
for _p in ILLUSTRATIVE_PLANS.values():
    _check(_p)
