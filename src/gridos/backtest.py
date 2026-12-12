"""Historical industrial billing replay and a printable Before-vs-After Savings Report."""
from __future__ import annotations

import argparse
import csv
import html
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from itertools import groupby
from math import isfinite, sin, tau
from io import StringIO
from pathlib import Path
from typing import TextIO

from gridos.l1_twin.abt_genco import Generator, analyze_schedule, read_schedule
from gridos.l5_intel.cerc_dsm import genco_block_payable
from gridos.l5_intel.tariff_optimizer import (
    UTILITIES, Battery, FlexibleLoad, IndustrialTariff, MaxDemandGuard, billing_windows,
    demo_tariff, local_time, optimize_battery,
)
from gridos.l5_intel.tariffs import rate_at

MAX_SAMPLES = 527_040
MONTHLY_DISPATCH_THRESHOLD = 10_000
DEFAULT_LOADS = (FlexibleLoad("Shift a chiller stage", 45), FlexibleLoad("Reschedule a process pump", 25))
SAMPLE_PROFILES = ("factory", "data_center")


@dataclass(frozen=True)
class ProjectCosts:
    capital_inr: float
    annual_opex_inr: float = 0.0

    def __post_init__(self):
        if not isfinite(self.capital_inr) or self.capital_inr <= 0 or not isfinite(self.annual_opex_inr) or self.annual_opex_inr < 0:
            raise ValueError("project costs require positive CAPEX and nonnegative annual OPEX")


def sample_csv(profile: str) -> StringIO:
    if profile not in SAMPLE_PROFILES:
        raise ValueError(f"choose a sample from {SAMPLE_PROFILES}")
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(("timestamp", "kw", "pf", "solar_kw", "planned_solar_kw"))
    start = datetime(2026, 1, 1)
    for i in range(31 * 96):
        timestamp = start + timedelta(minutes=i * 15)
        hour = timestamp.hour + timestamp.minute / 60
        sun = max(0.0, sin(tau * (hour - 6) / 24))
        if profile == "factory":
            kw = 250 + (170 if 7 <= hour < 22 else 0) + (135 if 18 <= hour < 20 else 0)
            kw *= 0.82 if timestamp.weekday() >= 5 else 1
            pf, solar, planned = (0.89 + 0.06 * sun), 35 * sun, 75 * sun
        else:
            kw = 380 + 110 * sun + (85 if 18 <= hour < 21 else 0)
            pf, solar, planned = 0.98, 25 * sun, 45 * sun
        writer.writerow((timestamp.isoformat(timespec="minutes"), round(kw, 3), round(pf, 4), round(solar, 3), round(planned, 3)))
    output.seek(0)
    return output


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
        row["power_factor"] = row["import_kwh"] / row["import_kvah"] if row["import_kvah"] else None
        row["pf_adjustment_inr"] = _money(row["energy_inr"] * tariff.power_factor_adjustment_pct(row["power_factor"]) / 100)
        row["total_inr"] = _money(sum(row[field] for field in
                                     ("energy_inr", "demand_inr", "md_penalty_inr", "fixed_inr", "pf_adjustment_inr")))
    return list(groups.values())


def run_backtest(source: TextIO, tariff: IndustrialTariff, battery: Battery | None = None, *,
                 flexible_loads: tuple[FlexibleLoad, ...] = (), abt_source: TextIO | None = None,
                 generator: Generator | None = None, project_costs: ProjectCosts | None = None) -> dict:
    data = read_intervals(source)
    stamps = [r.timestamp for r in data]
    minutes = _cadence(stamps)
    baseline = [max(0.0, r.kw - r.solar_kw) for r in data]
    net = [r.kw - r.solar_kw - r.planned_solar_kw for r in data]
    pf = [r.power_factor for r in data]
    optimized = [max(0.0, kw) for kw in net]
    monthly_dispatch = bool(battery and len(stamps) > MONTHLY_DISPATCH_THRESHOLD)
    if battery and monthly_dispatch:
        optimized = []
        for _, indices in groupby(range(len(stamps)), key=lambda i: (stamps[i].year, stamps[i].month)):
            month = list(indices)
            window = slice(month[0], month[-1] + 1)
            optimized.extend(optimize_battery(stamps[window], net[window], pf[window], tariff, minutes, battery))
    elif battery:
        optimized = optimize_battery(stamps, net, pf, tariff, minutes, battery)
    before, after = (_bill(stamps, grid, pf, tariff, minutes) for grid in (baseline, optimized))
    # Monthly PF slabs are evaluated after dispatch. Compare against the feasible no-dispatch alternative.
    storage_used = bool(battery)
    if battery and tariff.pf_slabs:
        solar_only = _bill(stamps, [max(0, kw) for kw in net], pf, tariff, minutes)
        if sum(row["total_inr"] for row in solar_only) < sum(row["total_inr"] for row in after):
            after = solar_only
            storage_used = False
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
    savings = _money(baseline_cost - optimized_cost)
    annual_savings = _money(savings * 12 / len(before)) if complete else None
    annual_basis = ("single 12-month modeled replay" if len(before) == 12 else
                    f"annualized from {len(before)} complete billing month(s)") if complete else None
    roi = None
    if annual_savings is not None and project_costs is not None:
        net_savings = _money(annual_savings - project_costs.annual_opex_inr)
        roi = {"annual_net_savings_inr": net_savings,
               "first_year_roi_pct": round(100 * net_savings / project_costs.capital_inr, 2),
               "simple_payback_years": round(project_costs.capital_inr / net_savings, 2) if net_savings > 0 else None}
    return {"start_ist": stamps[0].isoformat(), "end_ist_exclusive": end.isoformat(),
            "sample_minutes": minutes, "intervals": len(data), "utility": tariff.utility,
            "tariff_reference": tariff.reference, "energy_basis": tariff.energy_basis,
            "complete_billing_months": complete, "battery": asdict(battery) if battery else None,
            "storage_dispatch": ("monthly" if monthly_dispatch else "full horizon") if storage_used else None,
            "baseline": {"cost_inr": baseline_cost, "peak_kva": baseline_peak, "months": before},
            "optimized": {"cost_inr": optimized_cost, "peak_kva": optimized_peak, "months": after},
            "savings_inr": savings, "annual_savings_inr": annual_savings, "annual_basis": annual_basis,
            "project_costs": asdict(project_costs) if project_costs else None, "investment": roi,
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
              ("Savings per year", money(result.get("annual_savings_inr"))),
              ("Annual estimate basis", result.get("annual_basis") or "Complete billing month required"),
              ("First-year ROI", f'{result["investment"]["first_year_roi_pct"]:,.2f}%' if result.get("investment") else "CAPEX and annual savings required"),
              ("Simple payback", f'{result["investment"]["simple_payback_years"]:,.2f} years'
               if result.get("investment") and result["investment"]["simple_payback_years"] is not None else "—"),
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
    if result.get("storage_dispatch") == "monthly":
        battery = " BESS dispatch uses historical load and prices, with equal starting and ending charge within each month."
    elif result.get("storage_dispatch"):
        battery = " BESS dispatch uses historical load and prices, with equal starting and ending charge over the replay."
    elif result["battery"]:
        battery = " The solar-only case had a lower modeled bill after PF adjustment."
    else:
        battery = ""
    sample = f'<p>Built-in synthetic profile: {html.escape(result["sample_profile"])}</p>' if result.get("sample_profile") else ""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Before-vs-After Savings Report</title><style>
body{{font:16px system-ui,sans-serif;color:#172733;max-width:980px;margin:40px auto;padding:0 20px}}
dt{{font-weight:600}} dd{{margin:0}} dl{{display:grid;grid-template-columns:1fr 2fr;gap:.5rem}}
table{{border-collapse:collapse;width:100%}} th,td{{border-bottom:1px solid #a1b2b8;text-align:right;padding:.55rem}}
th:first-child{{text-align:left}} caption{{text-align:left;font-weight:bold;margin-bottom:.6rem}}
tr{{break-inside:avoid}} @media print{{body{{margin:0}} button{{display:none}}}}
</style><h1>Before-vs-After Savings Report</h1>
<p>Grid-OS historical simulation · {result["intervals"]:,} intervals at {result["sample_minutes"]} minute cadence</p>
{sample}
<button type="button" onclick="window.print()">Print / Save as PDF</button>
<dl>{summary}</dl><table><caption>Monthly baseline and optimized results</caption>
<thead><tr><th>Month</th><th>Baseline kVA</th><th>Optimized kVA</th><th>Baseline kVAh</th><th>Optimized kVAh</th>
<th>Baseline PF</th><th>Optimized PF</th><th>Baseline bill</th><th>Optimized bill</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
{coverage}<p>Apparent demand uses a 15-minute trailing average and applies the logged power factor to net imports.
Existing solar is included in both cases, and planned solar is included in the optimized case. Export and taxes are excluded.{battery}</p>
<p>Use the published tariff order and contract to validate the assumptions before settlement.</p></html>"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?")
    parser.add_argument("--sample", choices=SAMPLE_PROFILES)
    parser.add_argument("--utility", choices=UTILITIES, default="MSEDCL")
    parser.add_argument("--contract-kva", type=float, default=500)
    parser.add_argument("--tariff-json", type=Path)
    parser.add_argument("--battery-kw", type=float)
    parser.add_argument("--battery-kwh", type=float)
    parser.add_argument("--abt-csv", type=Path)
    parser.add_argument("--generator-json", type=Path)
    parser.add_argument("--capital-inr", type=float)
    parser.add_argument("--annual-opex-inr", type=float, default=0)
    parser.add_argument("--out", type=Path, default=Path("savings-report.html"))
    parser.add_argument("--pdf-out", type=Path)
    args = parser.parse_args(argv)
    try:
        if (args.csv is None) == (args.sample is None):
            raise ValueError("supply either a meter CSV or --sample")
        tariff = (IndustrialTariff.from_mapping(json.loads(args.tariff_json.read_text(encoding="utf-8"))) if args.tariff_json
                  else demo_tariff(args.utility, args.contract_kva))
        if (args.battery_kw is None) != (args.battery_kwh is None):
            raise ValueError("specify both --battery-kw and --battery-kwh")
        battery = Battery(args.battery_kwh, args.battery_kw) if args.battery_kw is not None else None
        generator = Generator(**json.loads(args.generator_json.read_text(encoding="utf-8"))) if args.generator_json else None
        from contextlib import ExitStack
        with ExitStack() as stack:
            abt = stack.enter_context(args.abt_csv.open(encoding="utf-8-sig", newline="")) if args.abt_csv else None
            source = stack.enter_context(args.csv.open(encoding="utf-8-sig", newline="") if args.csv else sample_csv(args.sample))
            costs = ProjectCosts(args.capital_inr, args.annual_opex_inr) if args.capital_inr is not None else None
            report = run_backtest(source, tariff, battery, flexible_loads=DEFAULT_LOADS, abt_source=abt,
                                  generator=generator, project_costs=costs)
        if args.sample:
            report["sample_profile"] = args.sample
        args.out.write_text(report_html(report), encoding="utf-8")
        if args.pdf_out:
            from gridos.reports.savings_pdf import report_pdf
            args.pdf_out.write_bytes(report_pdf(report))
    except (ValueError, OSError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
