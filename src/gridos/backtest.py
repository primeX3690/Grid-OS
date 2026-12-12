"""Historical industrial billing replay and a printable Before-vs-After Savings Report."""
from __future__ import annotations

import argparse
import csv
import html
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from math import isfinite
from pathlib import Path
from typing import TextIO

from gridos.l1_twin.abt_genco import Generator, analyze_schedule, read_schedule
from gridos.l5_intel.cerc_dsm import genco_block_payable
from gridos.l5_intel.tariff_optimizer import (
    UTILITIES, Battery, FlexibleLoad, IndustrialTariff, MaxDemandGuard, billing_windows,
    demo_tariff, local_time, optimize_battery,
)
from gridos.l5_intel.tariffs import rate_at

MAX_SAMPLES = 100_000
DEFAULT_LOADS = (FlexibleLoad("Shift a chiller stage", 45), FlexibleLoad("Reschedule a process pump", 25))


@dataclass(frozen=True)
class MeterInterval:
    timestamp: datetime
    kw: float
    power_factor: float
    solar_kw: float = 0.0
    planned_solar_kw: float = 0.0


def read_intervals(source: TextIO) -> list[MeterInterval]:
    intervals = []
    reader = csv.DictReader(source)
    headers = set(reader.fieldnames or ())
    if not {"timestamp", "kw"} <= headers or not ({"pf", "kva"} & headers):
        raise ValueError("CSV requires timestamp, kw and either pf or kva")
    for row_no, row in enumerate(reader, 2):
        if len(intervals) >= MAX_SAMPLES:
            raise ValueError(f"CSV exceeds {MAX_SAMPLES:,} intervals")
        try:
            stamp = local_time(datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")))
            kw, solar, planned = (float(row["kw"]), float(row.get("solar_kw") or 0), float(row.get("planned_solar_kw") or 0))
            kva = float(row["kva"]) if row.get("kva") else None
            if kva is not None and (not isfinite(kva) or kva < kw or kva < 0 or (kva > 0 and kw == 0)):
                raise ValueError("invalid kVA for the fixed-power-factor billing model")
            meter_pf = kw / kva if kva else None
            if not row.get("pf") and kva is None:
                raise ValueError("each row needs pf or kva")
            pf = float(row["pf"]) if row.get("pf") else (meter_pf if meter_pf is not None else 1.0)
            if meter_pf is not None and abs(meter_pf - pf) > 0.02:
                raise ValueError("kVA and power factor disagree")
            if not all(isfinite(v) and v >= 0 for v in (kw, solar, planned)) or not 0 < pf <= 1:
                raise ValueError("invalid load, generation or power factor")
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"CSV row {row_no}: {exc}") from exc
        intervals.append(MeterInterval(stamp, kw, pf, solar, planned))
    return intervals


def _cadence(stamps: list[datetime]) -> int:
    if len(stamps) < 2:
        raise ValueError("provide at least two contiguous intervals to establish cadence")
    step = stamps[1] - stamps[0]
    if step not in (timedelta(minutes=1), timedelta(minutes=15)):
        raise ValueError("CSV cadence must be one or 15 minutes")
    minutes = int(step.total_seconds() // 60)
    if any(stamp.minute % minutes or stamp.second or stamp.microsecond for stamp in stamps):
        raise ValueError("timestamps must mark IST interval starts")
    if any(b - a != step for a, b in zip(stamps, stamps[1:])):
        raise ValueError("CSV contains a gap, duplicate or out-of-order interval")
    if len(stamps) * minutes < 15:
        raise ValueError("provide at least one full 15-minute window")
    return minutes


def _money(value: float | Decimal) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01")))


def _bill(stamps, grid, pf, tariff, minutes):
    plan = tariff.energy_plan
    kva = [kw / factor for kw, factor in zip(grid, pf)]
    hours = minutes / 60
    groups = {}
    for stamp, kw, apparent in zip(stamps, grid, kva):
        month = stamp.strftime("%Y-%m")
        row = groups.setdefault(month, {"month": month, "peak_kva": None, "energy_inr": Decimal(0),
                                        "import_kwh": 0.0, "import_kvah": 0.0, "samples": 0})
        row["samples"] += 1
        row["import_kwh"] += kw * hours
        row["import_kvah"] += apparent * hours
        billed = apparent if tariff.energy_basis == "kVAh" else kw
        row["energy_inr"] += Decimal(str(billed * hours)) * rate_at(plan, stamp)
    for (year, month), window in billing_windows(stamps, minutes):
        row = groups[f"{year:04}-{month:02}"]
        row["peak_kva"] = max(row["peak_kva"] or 0, sum(kva[i] for i in window) / len(window))
    for row in groups.values():
        peak = row["peak_kva"]
        if peak is None:
            raise ValueError(f"{row['month']} has fewer than 15 minutes of meter data")
        row["energy_inr"] = _money(row["energy_inr"])
        billed_kva = max(peak, tariff.contract_kva * tariff.minimum_billed_demand_fraction)
        row["demand_inr"] = _money(billed_kva * tariff.demand_inr_per_kva)
        row["md_penalty_inr"] = _money(max(0.0, peak - tariff.contract_kva) * tariff.excess_inr_per_kva)
        row["fixed_inr"] = _money(tariff.fixed_monthly_inr)
        row["total_inr"] = _money(sum(row[field] for field in ("energy_inr", "demand_inr", "md_penalty_inr", "fixed_inr")))
        row["power_factor"] = row["import_kwh"] / row["import_kvah"] if row["import_kvah"] else None
    return list(groups.values())


def run_backtest(source: TextIO, tariff: IndustrialTariff, battery: Battery | None = None, *,
                 flexible_loads: tuple[FlexibleLoad, ...] = (), abt_source: TextIO | None = None,
                 generator: Generator | None = None) -> dict:
    data = read_intervals(source)
    stamps = [r.timestamp for r in data]
    minutes = _cadence(stamps)
    baseline = [max(0.0, r.kw - r.solar_kw) for r in data]
    net = [r.kw - r.solar_kw - r.planned_solar_kw for r in data]
    pf = [r.power_factor for r in data]
    optimized = (optimize_battery(stamps, net, pf, tariff, minutes, battery) if battery else
                 [max(0.0, kw) for kw in net])
    before, after = (_bill(stamps, grid, pf, tariff, minutes) for grid in (baseline, optimized))
    guard = MaxDemandGuard(tariff.contract_kva, sample_minutes=minutes, flexible_loads=flexible_loads)
    alerts = 0
    examples = []
    for stamp, kw, factor in zip(stamps, baseline, pf):
        observed_at = stamp + timedelta(minutes=minutes)
        alert = guard.observe(observed_at, kw / factor)
        if alert:
            alerts += 1
            if len(examples) < 10:
                examples.append({"at_ist": observed_at.isoformat(), **asdict(alert)})
    dsm_avoided = None
    if (abt_source is None) != (generator is None):
        raise ValueError("provide both an ABT CSV and generator configuration")
    if abt_source is not None and generator is not None:
        blocks = analyze_schedule(read_schedule(abt_source), generator, settle=genco_block_payable)
        if all(r["baseline_payable_inr"] is not None and r["modeled_payable_inr"] is not None for r in blocks):
            # Penalties are amounts payable. Foregone or extra receivables are separate from avoided penalties.
            dsm_avoided = _money(sum(max(0, r["baseline_payable_inr"]) - max(0, r["modeled_payable_inr"]) for r in blocks))
    baseline_cost, optimized_cost = (_money(sum(m["total_inr"] for m in months)) for months in (before, after))
    baseline_peak, optimized_peak = (max(m["peak_kva"] for m in months) for months in (before, after))
    step = timedelta(minutes=minutes)
    complete = stamps[0].day == 1 and not any((stamps[0].hour, stamps[0].minute))
    end = stamps[-1] + step
    complete = complete and end.day == 1 and not any((end.hour, end.minute))
    return {"start_ist": stamps[0].isoformat(), "end_ist_exclusive": end.isoformat(),
            "sample_minutes": minutes, "intervals": len(data), "utility": tariff.utility,
            "tariff_reference": tariff.reference, "energy_basis": tariff.energy_basis,
            "complete_billing_months": complete, "battery": asdict(battery) if battery else None,
            "baseline": {"cost_inr": baseline_cost, "peak_kva": baseline_peak, "months": before},
            "optimized": {"cost_inr": optimized_cost, "peak_kva": optimized_peak, "months": after},
            "savings_inr": _money(baseline_cost - optimized_cost),
            "peak_kva_shaved": round(baseline_peak - optimized_peak, 3),
            "md_penalties_avoided_inr": _money(sum(b["md_penalty_inr"] - a["md_penalty_inr"] for b, a in zip(before, after))),
            "dsm_penalties_avoided_inr": dsm_avoided, "md_alerts": alerts, "alert_examples": examples}


def report_html(result: dict) -> str:
    money = lambda v: "Not modeled" if v is None else f"₹{v:,.2f}"
    power_factor = lambda v: "—" if v is None else f"{v:.3f}"
    fields = (("Utility and tariff", html.escape(result["tariff_reference"])),
              ("Period (IST)", f'{result["start_ist"]} to {result["end_ist_exclusive"]}'),
              ("Energy billing basis", result["energy_basis"]),
              ("Modeled bill savings", money(result["savings_inr"])),
              ("Peak demand shaved", f'{result["peak_kva_shaved"]:,.2f} kVA'),
              ("MD penalties avoided", money(result["md_penalties_avoided_inr"])),
              ("DSM penalties avoided", money(result["dsm_penalties_avoided_inr"])),
              ("Projected breach alerts", str(result["md_alerts"])))
    summary = "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in fields)
    rows = []
    for before, after in zip(result["baseline"]["months"], result["optimized"]["months"]):
        rows.append(f'<tr><th scope="row">{before["month"]}</th><td>{before["peak_kva"]:,.2f}</td>'
                    f'<td>{after["peak_kva"]:,.2f}</td><td>{before["import_kvah"]:,.2f}</td><td>{after["import_kvah"]:,.2f}</td>'
                    f'<td>{power_factor(before["power_factor"])}</td><td>{power_factor(after["power_factor"])}</td>'
                    f'<td>{money(before["total_inr"])}</td><td>{money(after["total_inr"])}</td></tr>')
    coverage = "" if result["complete_billing_months"] else (
        "<p>The CSV covers a partial billing month. Demand, penalties and savings use the observed windows. "
        "Monthly fixed fees are modeled per calendar month represented.</p>")
    battery = (" BESS dispatch uses historical prices and load with full look-ahead and equal starting and ending charge."
               if result["battery"] else "")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Before-vs-After Savings Report</title><style>
body{{font:16px system-ui,sans-serif;color:#172733;max-width:980px;margin:40px auto;padding:0 20px}}
dt{{font-weight:600}} dd{{margin:0}} dl{{display:grid;grid-template-columns:1fr 2fr;gap:.5rem}}
table{{border-collapse:collapse;width:100%}} th,td{{border-bottom:1px solid #a1b2b8;text-align:right;padding:.55rem}}
th:first-child{{text-align:left}} caption{{text-align:left;font-weight:bold;margin-bottom:.6rem}}
tr{{break-inside:avoid}} @media print{{body{{margin:0}} button{{display:none}}}}
</style><h1>Before-vs-After Savings Report</h1>
<p>Grid-OS historical simulation · {result["intervals"]:,} intervals at {result["sample_minutes"]} minute cadence</p>
<button type="button" onclick="window.print()">Print / Save as PDF</button>
<dl>{summary}</dl><table><caption>Monthly baseline and optimized results</caption>
<thead><tr><th>Month</th><th>Baseline kVA</th><th>Optimized kVA</th><th>Baseline kVAh</th><th>Optimized kVAh</th>
<th>Baseline PF</th><th>Optimized PF</th><th>Baseline bill</th><th>Optimized bill</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
{coverage}<p>Apparent demand uses a 15-minute trailing average and applies the logged power factor to net imports.
Existing solar is included in both cases, and planned solar is included in the optimized case. Export and taxes are excluded.{battery}</p>
<p>Use the published tariff order and contract to validate the assumptions before settlement.</p></html>"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--utility", choices=UTILITIES, default="MSEDCL")
    parser.add_argument("--contract-kva", type=float, default=500)
    parser.add_argument("--tariff-json", type=Path)
    parser.add_argument("--battery-kw", type=float)
    parser.add_argument("--battery-kwh", type=float)
    parser.add_argument("--abt-csv", type=Path)
    parser.add_argument("--generator-json", type=Path)
    parser.add_argument("--out", type=Path, default=Path("savings-report.html"))
    args = parser.parse_args(argv)
    try:
        tariff = (IndustrialTariff.from_mapping(json.loads(args.tariff_json.read_text(encoding="utf-8"))) if args.tariff_json
                  else demo_tariff(args.utility, args.contract_kva))
        if (args.battery_kw is None) != (args.battery_kwh is None):
            raise ValueError("specify both --battery-kw and --battery-kwh")
        battery = Battery(args.battery_kwh, args.battery_kw) if args.battery_kw is not None else None
        generator = Generator(**json.loads(args.generator_json.read_text(encoding="utf-8"))) if args.generator_json else None
        from contextlib import ExitStack
        with ExitStack() as stack:
            abt = stack.enter_context(args.abt_csv.open(encoding="utf-8-sig", newline="")) if args.abt_csv else None
            source = stack.enter_context(args.csv.open(encoding="utf-8-sig", newline=""))
            report = run_backtest(source, tariff, battery, flexible_loads=DEFAULT_LOADS, abt_source=abt, generator=generator)
        args.out.write_text(report_html(report), encoding="utf-8")
    except (ValueError, OSError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
