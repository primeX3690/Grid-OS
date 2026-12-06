"""Synthetic demo data: realistic-looking CSV/JSON inputs for every loader, so a live demo runs without any confidential utility or refinery data.

EVERYTHING HERE IS SYNTHETIC. File names start with ``SYN_``, unit/segment/site names carry ``SYN-``, and ``MANIFEST.json`` records ``"synthetic": true`` with the seed and a SHA-256 per file.
The generator is deterministic (same seed -> byte-identical files). Numbers are shaped by published typical practice (IEC 60076-7 Annex E constants, regional demand shapes) but describe
no real transformer, refinery, feeder or utility. Replacing a file with the real one needs no code change: the same loader reads it (``verify`` shows which loader each file goes through).

What stays YOUR data (the code ships no default for it): real transformer heat-run reports, utility ignition history, the named refinery's tie/load list, the hydrogen net-back fraction.
The demo uses a clearly flagged demo value for the net-back fraction in ``hydrogen/SYN_netback_DEMO.json``; it is a file you replace, never a constant in the code.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

DEFAULT_SEED = 2026


def _w(path: Path, header: list, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(header)
        for r in rows:
            w.writerow(r); n += 1
    return n


def _refinery(out: Path, rng) -> dict:
    sites = {
        "A": ([("GT1", 42, 50, 4.5, 0.04, 0.5), ("GT2", 40, 50, 4.5, 0.04, 0.5), ("GT3", 38, 50, 4.5, 0.04, 0.5), ("ST1", 28, 36, 3.5, 0.05, 1.5), ("ST2", 20, 30, 3.5, 0.05, 1.5)],
               [("SYN-crude_unit_drives", 58, 0), ("SYN-FCC_compressors", 47, 0), ("SYN-utilities_cooling", 32, 1), ("SYN-hydrotreater", 29, 1), ("SYN-hydrogen_plant", 20, 1),
                ("SYN-tank_farm_pumps", 18, 2), ("SYN-flare_gas_recovery", 9, 2), ("SYN-wastewater", 10, 2), ("SYN-offsites", 15, 3), ("SYN-marine_terminal", 11, 3), ("SYN-admin_workshops", 10, 4)]),
        "B": ([("GT1", 30, 38, 4.2, 0.04, 0.5), ("GT2", 28, 38, 4.2, 0.04, 0.5), ("ST1", 18, 26, 3.4, 0.05, 1.5)],
              [("SYN-process_drives", 40, 0), ("SYN-compressors", 31, 0), ("SYN-cooling_water", 14, 1), ("SYN-tank_pumps", 9, 2), ("SYN-offsites", 8, 3), ("SYN-admin", 6, 4)]),
    }
    files = {}
    for k, (gens, loads) in sites.items():
        jit = lambda v: round(float(v) * float(1 + rng.normal(0, 0.01)), 2)
        gens = [(f"SYN-{n}", min(jit(p), mx), mx, h, d, tg) for n, p, mx, h, d, tg in gens]
        files[f"refinery/SYN_site{k}_gens.csv"] = _w(out / f"refinery/SYN_site{k}_gens.csv", ["name", "p_mw", "p_max_mw", "h_s", "droop", "tau_g_s"], gens)
        files[f"refinery/SYN_site{k}_loads.csv"] = _w(out / f"refinery/SYN_site{k}_loads.csv", ["name", "mw", "priority"], [(n, jit(m), p) for n, m, p in loads])
    return files


def _demand(out: Path, rng_seed: int) -> dict:
    from gridos.l5_intel.regions import REGIONS, RegionProfile, generate_load
    us = RegionProfile("US", "United States (synthetic shape)", 60.0, 700_000, 0.62, 12.0, 13.0, 6.0, 0.10, 0.10, ((9, 2.5, 0.55), (18, 2.8, 0.65)), 0.88, 390.0)
    profs = {"IN": REGIONS["IN"], "NP": REGIONS["NP"], "EU": REGIONS["EU"], "ME": REGIONS["ME"], "US": us}
    files = {}
    t0 = dt.datetime(2026, 1, 1)
    for code, p in profs.items():
        hrs = 24 * 60
        _, temp, load = generate_load(p, hrs, seed=rng_seed + sum(map(ord, code)))
        r = np.random.default_rng(rng_seed + 99 + sum(map(ord, code)))
        gaps = set(r.choice(hrs, size=max(2, hrs // 300), replace=False).tolist())              # ~0.3 % missing values: the loader must interpolate and count them
        rows = [((t0 + dt.timedelta(hours=i)).isoformat(), "" if i in gaps else round(float(load[i]), 1), round(float(temp[i]), 2)) for i in range(hrs)]
        files[f"demand/SYN_demand_{code}.csv"] = _w(out / f"demand/SYN_demand_{code}.csv", ["timestamp", "load_mw", "temp_c"], rows)
    return files


def _transformers(out: Path, rng) -> dict:
    from gridos.l1_twin.transformer_thermal import Rating, State, simulate
    units = {}
    for i in range(1, 7):
        units[f"SYN-TX-{i:02d}"] = Rating(s_rated_mva=float(rng.choice([20, 31.5, 40, 50, 63])), d_theta_or=round(float(rng.normal(52, 2.0)), 1), hg_r=round(float(rng.normal(26, 1.5)), 1),
                                          R=round(float(rng.normal(6.0, 0.4)), 2), x=0.8, y=1.3, tau_o_min=round(float(rng.normal(210, 12)), 0), tau_w_min=10.0)
    rep = [(u, r.s_rated_mva, r.d_theta_or, r.hg_r, r.R, r.x, r.y, r.tau_o_min, r.tau_w_min, "2024-03-%02d" % (int(u[-2:]) + 4), f"SYN-HEATRUN-{u[-2:]}") for u, r in units.items()]
    files = {"transformer/SYN_transformer_heatrun_reports.csv": _w(out / "transformer/SYN_transformer_heatrun_reports.csv",
                                                                   ["unit_id", "s_rated_mva", "d_theta_or_k", "hg_r_k", "R", "x", "y", "tau_o_min", "tau_w_min", "test_date", "report_ref"], rep)}
    rows = []
    n, dt_min = 576, 5.0                                                                       # 2 days at 5 min
    t = np.arange(n) * dt_min / 60.0
    for u, r in units.items():
        K = np.clip(0.75 + 0.25 * np.sin((t - 9) / 24 * 2 * np.pi) + 0.08 * np.sin((t - 19) / 24 * 4 * np.pi) + rng.normal(0, 0.02, n), 0.2, 1.4)
        amb = 28 + 7 * np.sin((t - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.3, n)
        top = simulate(r, K, amb, dt_min, State(amb[0] + r.d_theta_or * 0.5, 0, 0))["top_oil_c"] + rng.normal(0, 0.4, n)
        if u == "SYN-TX-04":
            top = top + np.clip((np.arange(n) - 300) / 60.0, 0, 1) * 9.0                       # cooling-fault drift: measured top oil climbs 9 K above the model
        rows += [(u, round(i * dt_min, 1), round(float(K[i]), 4), round(float(amb[i]), 2), round(float(top[i]), 2)) for i in range(n)]
    files["transformer/SYN_transformer_loading.csv"] = _w(out / "transformer/SYN_transformer_loading.csv", ["unit_id", "ts_min", "load_pu", "ambient_c", "top_oil_c"], rows)
    return files


def _wildfire(out: Path, rng) -> dict:
    from gridos.l4_ai.wildfire_psps import Segment, risk
    nseg, days = 24, 30
    seg_static = [(f"SYN-SEG-{i:03d}", float(np.clip(rng.beta(2, 2), 0.05, 1)), float(np.clip(rng.beta(3, 2), 0.1, 1))) for i in range(nseg)]
    flag_days = set(rng.choice(days, size=6, replace=False).tolist())                          # red-flag days: wind + dry
    recs = []
    for d in range(days):
        for hh in range(24):
            wind_base = 6 + 5 * np.sin((hh - 14) / 24 * 2 * np.pi) + (9 if d in flag_days else 0)
            rh_base = 45 - 12 * np.sin((hh - 14) / 24 * 2 * np.pi) - (16 if d in flag_days else 0)
            fm_base = 11 - 3 * np.sin((hh - 14) / 24 * 2 * np.pi) - (3 if d in flag_days else 0)
            for name, veg, expo in seg_static:
                g = float(max(0, wind_base + rng.gamma(2, 2) - 2)); rh = float(np.clip(rh_base + rng.normal(0, 5), 5, 95)); fm = float(np.clip(fm_base + rng.normal(0, 1.2), 3, 25))
                rk = risk(Segment(name, None, gust_ms=g, rh_pct=rh, fuel_moisture_pct=fm, veg_index=veg, exposure=expo))
                recs.append([name, (dt.datetime(2026, 9, 1) + dt.timedelta(days=d, hours=hh)).isoformat(), 0, round(g, 2), round(rh, 1), round(fm, 1), round(veg, 3), round(expo, 3), rk])
    rk_arr = np.array([r[-1] for r in recs]); w = rk_arr ** 1.5; p = np.clip(32.0 * w / w.sum(), 0, 0.5)
    ign = rng.random(len(recs)) < p                                                            # ignitions drawn from a latent hazard that rises with the same drivers (synthetic)
    if ign.sum() < 12:
        ign[np.argsort(-rk_arr)[:12]] = True
    for r, i in zip(recs, ign):
        r[2] = int(i)
    files = {"wildfire/SYN_ignition_history.csv": _w(out / "wildfire/SYN_ignition_history.csv", ["segment", "ts", "ignition", "gust_ms", "rh_pct", "fuel_moisture_pct", "veg_index", "exposure"], [r[:-1] for r in recs])}
    return files


def _hydrogen(out: Path) -> dict:
    t = np.arange(24)
    g = np.clip(120 * np.sin((t - 6) / 12 * np.pi), 0, None)
    price = np.where((t >= 10) & (t <= 15), -1500.0, np.where(t >= 18, 7000.0, 4000.0))          # INR/MWh, synthetic; negative midday as in a solar-saturated market
    files = {"hydrogen/SYN_curtailment_day.csv": _w(out / "hydrogen/SYN_curtailment_day.csv", ["hour", "gen_mw", "price"], [(int(a), round(float(b), 2), float(c)) for a, b, c in zip(t, g, price)])}
    p = out / "hydrogen/SYN_netback_DEMO.json"
    p.write_text(json.dumps({"synthetic": True, "netback_frac": 0.4, "scenario": "refinery_lowest",
                             "note": "DEMO VALUE ONLY. The net-back fraction is a project fact (site-gate value / contract price) that the code deliberately has no default for. Replace with the project's own number."}, indent=1))
    files["hydrogen/SYN_netback_DEMO.json"] = 1
    return files


def _meters(out: Path, rng) -> dict:
    n_m, n = 20, 3 * 96
    t0 = dt.datetime(2026, 1, 1)
    rows = []
    for m in range(n_m):
        base = rng.uniform(0.15, 0.9); i = np.arange(n)
        kwh = base * (1 + 0.5 * np.sin((i % 96 - 72) / 96 * 2 * np.pi)) * rng.normal(1, 0.05, n); kwh = np.clip(kwh, 0.02, None)
        if m == 3: kwh[100:130] = 0.4                                                           # stuck register
        if m == 7: kwh[50] = 9e5                                                                # absurd spike
        if m == 11: kwh[200] = -2.0                                                             # negative
        if m == 15: kwh[10:14] = np.nan                                                         # short comms gap
        rows += [(f"SYN-MTR-{m:03d}", (t0 + dt.timedelta(minutes=15 * k)).isoformat(), "" if np.isnan(kwh[k]) else round(float(kwh[k]), 4)) for k in range(n)]
    return {"meters/SYN_meters_15min.csv": _w(out / "meters/SYN_meters_15min.csv", ["meter_id", "ts", "kwh"], rows)}


def _templates(out: Path) -> dict:
    from gridos.l5_intel.data_ingest import write_templates
    paths = write_templates(str(out / "templates"))
    return {str(Path(p).relative_to(out)).replace("\\", "/"): 1 for p in paths}


def generate(out_dir: str | Path, seed: int = DEFAULT_SEED) -> dict:
    """Write all synthetic demo files under ``out_dir`` and a MANIFEST.json; returns the manifest."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    files: dict = {}
    files |= _refinery(out, rng); files |= _demand(out, seed); files |= _transformers(out, rng); files |= _wildfire(out, rng)
    files |= _hydrogen(out); files |= _meters(out, rng); files |= _templates(out)
    man = {"synthetic": True, "seed": seed, "generator": "gridos.demo.data.generate", "files": {k: {"rows": v, "sha256": hashlib.sha256((out / k).read_bytes()).hexdigest()} for k, v in sorted(files.items())},
           "notice": "ALL DATA IN THIS FOLDER IS SYNTHETIC. It describes no real utility, refinery, feeder or transformer."}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    (out / "README_DATA.txt").write_text(
        "SYNTHETIC DEMO DATA (seed %d)\n\nEvery file is generated, none is real. To use real data, replace the file with the same name/columns: the same loader reads it.\n"
        "  refinery/   gens + loads CSV  -> gridos.l4_ai.refinery_islanding_io.load_site\n  demand/     hourly load,temp  -> gridos.l5_intel.loaders.load_demand_csv\n"
        "  transformer/ heat-run reports + loading -> gridos.l1_twin.transformer_thermal.load_reports_csv / load_loading_csv\n  wildfire/   ignition history -> gridos.l4_ai.wildfire_psps.load_ignition_csv\n"
        "  hydrogen/   site day + net-back (demo value) -> gridos.l3_packets.curtailment_opt.load_day_csv, gridos.refdata.h2_value_inr_per_kg\n  meters/     15-min kWh -> gridos.l5_intel.ami_vee.validate\n"
        "  templates/  units/ratings/relays/telemetry/disturbance -> gridos data-check <kind> <file>\n" % seed)
    return man


def verify(data_dir: str | Path) -> list:
    """Run every file through the real loader it is meant for. Returns [(file, ok, detail)]. A real dataset dropped into the same paths is checked the same way."""
    d = Path(data_dir); res: list = []

    def chk(name, fn):
        try:
            res.append((name, True, fn()))
        except Exception as e:                                          # a loader refusing a file is the finding, not a crash
            res.append((name, False, f"{type(e).__name__}: {e}"))

    from gridos.l1_twin.transformer_thermal import fit_error, load_loading_csv, load_reports_csv
    from gridos.l3_packets.curtailment_opt import Site, load_day_csv, optimise
    from gridos.l4_ai.refinery_islanding_io import load_site
    from gridos.l4_ai.wildfire_psps import calibrate_threshold, load_ignition_csv
    from gridos.l5_intel.ami_vee import validate
    from gridos.l5_intel.data_ingest import check
    from gridos.l5_intel.loaders import load_demand_csv
    from gridos import refdata
    for k in "AB":
        chk(f"refinery/SYN_site{k}", lambda k=k: (lambda isl: f"{len(isl.gens)} gens, {len(isl.loads)} loads, import {isl.p_import_mw:.1f} MW")(load_site(str(d / f"refinery/SYN_site{k}_gens.csv"), str(d / f"refinery/SYN_site{k}_loads.csv"))))
    for c in ("IN", "NP", "EU", "ME", "US"):
        chk(f"demand/SYN_demand_{c}", lambda c=c: (lambda r: f"{r[3]['rows']} h, {r[3]['interpolated_load_values']} gaps interpolated, peak {r[2].max():.0f} MW")(load_demand_csv(str(d / f"demand/SYN_demand_{c}.csv"))))

    def tx():
        reps = load_reports_csv(str(d / "transformer/SYN_transformer_heatrun_reports.csv")); ld = load_loading_csv(str(d / "transformer/SYN_transformer_loading.csv"))
        err = {u: fit_error(reps[u], ld[u]["K"], ld[u]["ambient_c"], ld[u]["top_oil_c"], ld[u]["dt_min"]) for u in reps}
        worst = max(err, key=lambda u: err[u]["rms_k"])
        return f"{len(reps)} units; model-vs-measured top-oil RMS worst {worst} {err[worst]['rms_k']:.1f} K, others <= {max(v['rms_k'] for u, v in err.items() if u != worst):.1f} K"
    chk("transformer/SYN_transformer_*", tx)

    def wf():
        sc, ig = load_ignition_csv(str(d / "wildfire/SYN_ignition_history.csv"))
        return f"{len(sc)} segment-hours, {int(ig.sum())} ignitions, threshold at 2 % shut-off budget {calibrate_threshold(sc, ig, 0.02):.3f}"
    chk("wildfire/SYN_ignition_history", wf)

    def h2():
        g, p, dth = load_day_csv(str(d / "hydrogen/SYN_curtailment_day.csv")); nb = json.loads((d / "hydrogen/SYN_netback_DEMO.json").read_text())
        v = refdata.h2_value_inr_per_kg(nb["scenario"], nb["netback_frac"])
        r = optimise(Site(export_mw=60, bess_mw=30, bess_mwh=120, ely_mw=40, h2_value_per_kg=v), g, p, dth)
        return f"net-back {nb['netback_frac']} (DEMO) -> H2 value {v:.0f} INR/kg; optimiser revenue {r['revenue']:.0f} vs baseline {r['baseline_revenue']:.0f}"
    chk("hydrogen/*", h2)

    def mt():
        import collections
        by = collections.defaultdict(list)
        with open(d / "meters/SYN_meters_15min.csv", newline="") as fh:
            for r in csv.DictReader(fh):
                by[r["meter_id"]].append(float(r["kwh"]) if r["kwh"] != "" else float("nan"))
        bad = {m: int((validate(np.array(v), 50.0, 8)[1] == "invalid").sum()) for m, v in by.items()}
        flagged = sorted(m for m, n in bad.items() if n)
        return f"{len(by)} meters, {len(flagged)} with invalid intervals ({', '.join(flagged)}), {sum(bad.values())} intervals flagged"
    chk("meters/SYN_meters_15min", mt)
    for kind, f in (("units", "unit_table.csv"), ("ratings", "line_ratings.csv"), ("relays", "relay_settings.csv"), ("telemetry", "telemetry.csv"), ("disturbance", "disturbance.csv"),
                    ("emission-factors", "emission_factors.csv"), ("authorisation", "authorisation.json")):
        if (d / "templates" / f).exists():
            chk(f"templates/{f}", lambda kind=kind, f=f: "ok" if check(kind, str(d / "templates" / f)).get("ok") else f"data-check refused: {check(kind, str(d / 'templates' / f))}")
    return res
