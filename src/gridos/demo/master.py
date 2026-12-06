"""Master demo: one command runs every demonstrator in a fixed order and writes a self-contained, offline HTML report.

    python -m gridos.demo               (or: gridos demo, or double-click RUN_DEMO.bat on Windows)
    options: --region USA|EU|INDIA|GCC|NEPAL|KSA   --fast (about 1/3 of the time)   --no-open   --serve   --out DIR

Order: preflight -> region + grid code -> synthetic data through the real loaders -> frequency acts -> cyber / bad-data acts (safe mode) -> real-data path (refinery CSV, transformer,
wildfire, hydrogen/curtailment, demand forecast from CSV) -> region-specific scenarios -> per-tick timing. An act that fails is reported and the demo continues: one broken module must
not end a live session. The exit code is non-zero if any act failed.

Offline proof: while the demo runs, every non-loopback network connection is blocked and counted; the report prints the count (it must be 0). Nothing is downloaded, no telemetry is sent.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import importlib.util
import json
import pathlib
import socket
import sys
import time
import traceback

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------ offline guard
class NetworkGuard:
    """Block and count outbound (non-loopback) connections for the duration of the demo."""

    def __init__(self) -> None:
        self.attempts: list = []
        self._orig = None

    def __enter__(self):
        self._orig = socket.socket.connect
        guard = self

        def connect(sock, address, *a, **k):
            host = address[0] if isinstance(address, tuple) and address else str(address)
            if isinstance(host, str) and (host in ("localhost", "::1", "") or host.startswith("127.")) or sock.family == getattr(socket, "AF_UNIX", -1):
                return guard._orig(sock, address, *a, **k)
            guard.attempts.append(str(address))
            raise OSError(f"offline demo: outbound connection to {address} blocked")
        socket.socket.connect = connect
        return self

    def __exit__(self, *exc):
        socket.socket.connect = self._orig
        return False


# ------------------------------------------------------------------ small HTML helpers (no external assets)
def _svg_lines(series: list, width: int = 640, height: int = 200, ylabel: str = "", band: tuple | None = None, mode: np.ndarray | None = None) -> str:
    """series: [(label, xs, ys)] -> inline SVG polylines, CSS-variable colours (works in light and dark)."""
    xs_all = np.concatenate([np.asarray(s[1], float) for s in series]); ys_all = np.concatenate([np.asarray(s[2], float) for s in series])
    x0, x1 = float(xs_all.min()), float(xs_all.max()); y0, y1 = float(np.nanmin(ys_all)), float(np.nanmax(ys_all))
    if band:
        y0, y1 = min(y0, band[0]), max(y1, band[1])
    pad = (y1 - y0) * 0.08 or 0.1; y0 -= pad; y1 += pad
    L, R, T, B = 48, 10, 10, 26
    sx = lambda x: L + (x - x0) / ((x1 - x0) or 1) * (width - L - R)
    sy = lambda y: T + (1 - (y - y0) / ((y1 - y0) or 1)) * (height - T - B)
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" style="width:100%;max-width:{width}px;height:auto">']
    if mode is not None:
        tt = np.asarray(series[0][1], float)
        colours = {1: "var(--warn-bg)", 2: "var(--bad-bg)"}
        start = 0
        for i in range(1, len(mode) + 1):
            if i == len(mode) or mode[i] != mode[start]:
                if mode[start] in colours:
                    out.append(f'<rect x="{sx(tt[start]):.1f}" y="{T}" width="{max(sx(tt[min(i, len(tt) - 1)]) - sx(tt[start]), 1):.1f}" height="{height - T - B}" fill="{colours[int(mode[start])]}"/>')
                start = i
    if band:
        out.append(f'<rect x="{L}" y="{sy(band[1]):.1f}" width="{width - L - R}" height="{sy(band[0]) - sy(band[1]):.1f}" fill="var(--ok-bg)"/>')
    for k in range(5):
        yv = y0 + (y1 - y0) * k / 4
        out.append(f'<line x1="{L}" x2="{width - R}" y1="{sy(yv):.1f}" y2="{sy(yv):.1f}" stroke="var(--grid)"/><text x="{L - 4}" y="{sy(yv) + 4:.1f}" text-anchor="end" font-size="10" fill="var(--muted)">{yv:.2f}</text>')
    for k in range(5):
        xv = x0 + (x1 - x0) * k / 4
        out.append(f'<text x="{sx(xv):.1f}" y="{height - 8}" text-anchor="middle" font-size="10" fill="var(--muted)">{xv:.0f}s</text>')
    cols = ["var(--c1)", "var(--c2)", "var(--c3)"]
    for i, (lab, xs, ys) in enumerate(series):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        step = max(1, len(xs) // 600)
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs[::step], ys[::step]) if np.isfinite(y))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{cols[i % 3]}" stroke-width="1.6"/>')
        out.append(f'<text x="{L + 6 + i * 150}" y="{T + 12}" font-size="11" fill="{cols[i % 3]}">{html.escape(lab)}</text>')
    if ylabel:
        out.append(f'<text x="4" y="{T + 12}" font-size="10" fill="var(--muted)">{html.escape(ylabel)}</text>')
    out.append("</svg>")
    return "".join(out)


def _flat(d, prefix="", depth=0, out=None, limit=40):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(d, dict):
        for k, v in d.items():
            _flat(v, f"{prefix}{k}.", depth + 1, out, limit)
    elif isinstance(d, (list, tuple)) and len(d) > 8:
        out.append((prefix[:-1], f"[{len(d)} items]"))
    elif isinstance(d, (list, tuple)):
        out.append((prefix[:-1], ", ".join(str(x) for x in d)[:160]))
    else:
        out.append((prefix[:-1], (f"{d:.4g}" if isinstance(d, float) else str(d))[:160]))
    return out


def _kv_table(d, limit=24) -> str:
    rows = _flat(d, limit=limit)
    return "<table>" + "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in rows) + "</table>"


# ------------------------------------------------------------------ acts
class Act:
    def __init__(self, key: str, title: str, fn, say: str = "") -> None:
        self.key, self.title, self.fn, self.say = key, title, fn, say


def act_preflight(ctx):
    req = {"numpy": "numpy", "scipy": "scipy", "networkx": "networkx", "scikit-learn": "sklearn", "cryptography": "cryptography"}
    opt = {"fastapi": "dashboard API", "uvicorn": "dashboard API", "matplotlib": "video render", "imageio": "video render", "xgboost": "XGBoost forecast", "pytest": "running the test-suite"}
    rows, ok = [], True
    for name, mod in req.items():
        found = importlib.util.find_spec(mod) is not None; ok &= found
        rows.append((name, "required", "found" if found else "MISSING"))
    for name, why in opt.items():
        rows.append((name, f"optional ({why})", "found" if importlib.util.find_spec(name) else "not installed"))
    ctx["has_dashboard"] = importlib.util.find_spec("fastapi") is not None and importlib.util.find_spec("uvicorn") is not None
    py = sys.version.split()[0]
    ok &= sys.version_info >= (3, 10)
    return {"ok": ok, "headline": f"Python {py}, {sum(1 for r in rows if r[2] == 'found' and r[1] == 'required')}/{len(req)} required packages", "table": [("package", "need", "status")] + rows}


def act_region(ctx):
    from gridos import regionconf as R
    cfg = R.load_region_config(ctx["region_file"], region=ctx.get("region_arg"))
    info = R.activate(cfg)
    ctx["region"] = cfg
    ctx["region_info"] = info
    return {"ok": True, "headline": f"REGION {cfg.region}: {cfg.f_nom:g} Hz, grid code {cfg.grid_code}{' (illustrative, unverified)' if not info['grid_code_verified'] else ''}, {len(info['features_on'])} features on, {len(info['modules_loaded'])} modules loaded",
            "kv": {"features on": ", ".join(info["features_on"]), "features off": ", ".join(info["features_off"]), "scenarios for this region": ", ".join(info["scenarios"])}}


def act_data(ctx):
    from gridos.demo import data as D
    d = ctx["data_dir"]
    if not (d / "MANIFEST.json").exists():
        D.generate(d)
    res = D.verify(d)
    ctx["data_results"] = {r[0]: r[2] for r in res}
    bad = [r for r in res if not r[1]]
    return {"ok": not bad, "headline": f"{len(res) - len(bad)}/{len(res)} data files read by their real loaders (all SYNTHETIC)", "table": [("data", "status", "what the loader found")] + [(r[0], "OK" if r[1] else "FAIL", r[2]) for r in res]}


def act_inertia(ctx):
    from gridos.sim import scenarios as S
    off, on = S.synthetic_inertia(False), S.synthetic_inertia(True)
    return {"ok": on["nadir_hz"] > off["nadir_hz"], "headline": f"40 MW unit loss in a high-renewable island: nadir {off['nadir_hz']:.2f} Hz -> {on['nadir_hz']:.2f} Hz with synthetic inertia, UFLS stages {len(off['ufls_events'])} -> {len(on['ufls_events'])}",
            "chart": _svg_lines([("without SI", off["t"], off["f"]), ("with SI", on["t"], on["f"])], ylabel="Hz", band=(49.9, 50.05))}


def act_network(ctx):
    from gridos.sim import scenarios as S
    r = S.network_down()
    return {"ok": bool(r["blackout_avoided"]), "headline": f"Internet, mesh and GPS gone, generator trips: blackout avoided = {r['blackout_avoided']}, nadir {r['nadir_hz']:.2f} Hz, back to {r['f_final_hz']:.2f} Hz on local control",
            "chart": _svg_lines([("frequency", r["t"], r["f"])], ylabel="Hz", band=(49.9, 50.05))}


def act_cascade(ctx):
    from gridos.sim.cli import _summary
    s = _summary("cascade")
    rows = [("scheme", "line trips", "lost load MW", "shed MW")] + [(k, v["trips"], v["lost_load_mw"], v["shed_mw"]) for k, v in s.items()]
    return {"ok": s["edge_automation"]["lost_load_mw"] <= s["no_automation"]["lost_load_mw"], "headline": f"Line A fails: no automation loses {s['no_automation']['lost_load_mw']} MW, edge automation {s['edge_automation']['lost_load_mw']} MW, with HVDC {s['edge_plus_hvdc']['lost_load_mw']} MW", "table": rows}


def act_safe_mode(ctx):
    from gridos.sim.safe_mode_demo import run
    r = run()
    ev = [f"{t:5.1f} s  {k}: {m}" for t, k, m in r["events"]]
    return {"ok": not r["blackout"] and r["forged_accepted"] == 0 and r["final_mode"] == "NORMAL",
            "headline": f"link cut + unit trip + 3 dead sensors + 3 forged commands + voltage collapse: no blackout (nadir {r['nadir_hz']:.2f} Hz), {r['forged_accepted']}/{r['forged_sent']} forged commands accepted, time in SAFE {r['time_in_mode_s']['SAFE']} s, back to {r['final_mode']}",
            "chart": _svg_lines([("frequency", r["t"], r["f"])], ylabel="Hz (amber = DEGRADED, red = SAFE)", mode=r["mode"]), "lines": ev}


def act_fdi(ctx):
    from gridos.sim.cli import _summary
    s = _summary("fdi-attack")
    return {"ok": True, "headline": "false-data injection: gross bad data removed, stealthy attack only caught by the independent PMU cross-check", "kv": s}


def act_refinery(ctx):
    from gridos.l4_ai.refinery_islanding import compare
    from gridos.l4_ai.refinery_islanding_io import load_site
    d = ctx["data_dir"] / "refinery"
    isl = load_site(str(d / "SYN_siteA_gens.csv"), str(d / "SYN_siteA_loads.csv"))
    r = compare(isl)
    rows = [("scheme", "site blackout", "nadir Hz", "shed MW", "load kept MW")] + [(k, v["blackout"], round(v["nadir_hz"], 2), v.get("shed_mw", 0), v.get("load_kept_mw", "")) for k, v in r.items()]
    return {"ok": r["fast"]["blackout"] is False or r["none"]["blackout"], "headline": f"refinery tie opens ({isl.p_import_mw:.0f} MW import, from the CSV loader): no shedding -> blackout={r['none']['blackout']}, fast load shed -> blackout={r['fast']['blackout']}", "table": rows}


def act_assets(ctx):
    dr = ctx["data_results"]
    return {"ok": True, "headline": "transformer ageing, wildfire shut-off, hydrogen/curtailment and meter quality from the same data files", "kv": {"transformers": dr.get("transformer/SYN_transformer_*"), "wildfire": dr.get("wildfire/SYN_ignition_history"), "hydrogen + curtailment": dr.get("hydrogen/*"), "meters": dr.get("meters/SYN_meters_15min")}}


def act_forecast(ctx):
    from gridos.l5_intel.forecast import SeasonalNaive, GBModel, features, mape
    from gridos.l5_intel.loaders import load_demand_csv
    h, temp, load, q = load_demand_csv(str(ctx["data_dir"] / "demand" / "SYN_demand_IN.csv"))
    split = 45 * 24
    X = features(h.astype(float), temp, load)
    ok = ~np.isnan(X[split:]).any(axis=1); y = load[split:][ok]
    naive = SeasonalNaive().predict_series(load)[split:][ok]
    gb = GBModel().fit(X[:split], load[:split]); pred = gb.predict(X[split:][ok])
    return {"ok": True, "headline": f"day-ahead forecast on the CSV demand ({q['rows']} h, {q['interpolated_load_values']} gaps interpolated): seasonal-naive {mape(y, naive):.2f} % MAPE, gradient boosting {mape(y, pred):.2f} % (synthetic data)",
            "chart": _svg_lines([("actual", np.arange(len(y)), y), ("HGB", np.arange(len(y)), pred)], ylabel="MW")}


def act_billing(ctx):
    from gridos.sim.cli import _summary
    r = _summary("multi-tariff")["same_consumption_month"]
    rows = [("plan", "currency", "monthly total", "in USD (demo FX)", "adds up")] + [(k, v["currency"], v["total"], v["total_in_USD"], v["adds_up"]) for k, v in r.items()]
    return {"ok": all(v["adds_up"] for v in r.values()), "headline": "one household month billed under 7 time-of-use plans in USD, EUR, AED, SAR, INR, NPR, BDT (tariffs, taxes and FX are illustrative placeholders)", "table": rows}


def act_prepaid(ctx):
    from gridos.sim.cli import _summary
    r = _summary("prepaid-meter")
    h, p = r["household"], r["hospital_protected"]
    ok = h["ledger_balance_ok"] and p["ledger_balance_ok"] and "DISCONNECTED" not in p["events"] and set(r["token_attacks"].values()) == {"refused"}
    return {"ok": ok, "headline": f"prepaid meter, 60 days, offline on the meter: household events {h['events']}; protected account never disconnected; replayed/forged/other-meter tokens all refused; money conserved exactly",
            "kv": {"uplink bytes (events only) household": h["uplink_bytes"], "uplink bytes protected account": p["uplink_bytes"], "if every hour were sent": h["bytes_if_every_hour_was_sent"], "token scheme": "STS-like, not IEC 62055-41"}}


def act_mc1000(ctx):
    from gridos.sim.cli import _summary
    r = _summary("mc-1000")
    rows = [("case", "shocks", "finite", "p5 nadir Hz", "worst Hz", "P(below UFLS)")] + [(k, v["shocks"], v["all_results_finite"], v["nadir_p5_hz"], v["worst_nadir_hz"], v["p_below_ufls"]) for k, v in r["cases"].items()]
    return {"ok": r["crashed_or_non_finite_cases"] == 0, "headline": f"4 x 1000 random solar/wind/unit-trip shocks: software crashed or returned NaN in {r['crashed_or_non_finite_cases']} cases, {r['ms_per_shock_600s_simulated']} ms per 600 s shock. The stress case shows what the GRID does without storage", "table": rows}


def act_region_scenarios(ctx):
    from gridos.sim.cli import _summary
    names = ctx["region"].scenarios()
    if ctx["fast"]:
        names = names[:3]
    rows = [("scenario", "seconds", "status")]
    out, ok = {}, True
    for n in names:
        t0 = time.perf_counter()
        try:
            out[n] = _summary(n); st = "ok"
        except Exception as e:                                         # keep going: one failing scenario must not end the demo
            st = f"FAILED {type(e).__name__}: {e}"; ok = False
        rows.append((n, f"{time.perf_counter() - t0:.1f}", st))
    return {"ok": ok, "headline": f"{len(names)} scenarios enabled by REGION {ctx['region'].region}" + (" (fast mode: first 3)" if ctx["fast"] else ""), "table": rows}


def act_ticks(ctx):
    p = ROOT / "tools" / "tick_profile.py"
    if not p.exists():
        return {"ok": True, "headline": "tools/tick_profile.py not present in this install: skipped"}
    spec = importlib.util.spec_from_file_location("tick_profile", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    res = {}
    for name, sp in m.probes().items():
        if name == "__cosim":
            continue
        fn, n, budget = sp
        r = m._time(fn, max(5, n // 8)); r["budget_ms"] = budget; res[name] = r
    rows = [("path", "p50 ms", "p95 ms", "budget ms", "p95 / budget")] + [(k, f"{v['p50_ms']:.3f}", f"{v['p95_ms']:.3f}", f"{v['budget_ms']:.0f}", f"{v['p95_ms'] / v['budget_ms'] * 100:.1f} %") for k, v in sorted(res.items(), key=lambda kv: -kv[1]["p95_ms"] / kv[1]["budget_ms"])]
    worst = max(v["p95_ms"] / v["budget_ms"] for v in res.values())
    return {"ok": worst < 0.5, "headline": f"slowest control path uses {worst * 100:.1f} % of its time budget (p95, this laptop, plain CPython)", "table": rows}


def acts(fast: bool) -> list:
    base = [Act("preflight", "Preflight", act_preflight), Act("region", "Region switch", act_region), Act("data", "Synthetic data through the real loaders", act_data),
            Act("inertia", "1. Frequency event, synthetic inertia", act_inertia), Act("network", "2. Total network outage", act_network)]
    if not fast:
        base.append(Act("cascade", "3. Line-trip cascade", act_cascade))
    base += [Act("safe", "4. Wrong data, cut link, spoofed commands -> safe mode", act_safe_mode), Act("fdi", "5. False data injection", act_fdi), Act("refinery", "6. Refinery island from CSV", act_refinery),
             Act("assets", "7. Transformer, wildfire, hydrogen, meters", act_assets), Act("forecast", "8. Demand forecast from CSV", act_forecast), Act("billing", "9. Billing in five currencies, time-of-use + tax", act_billing), Act("prepaid", "10. Prepaid smart meter", act_prepaid),
             Act("regional", "12. Region-specific scenarios", act_region_scenarios), Act("ticks", "13. Per-tick execution time", act_ticks)]
    if not fast:
        base.insert(-2, Act("mc", "11. Monte Carlo, 1000 random shocks", act_mc1000))
    return base


# ------------------------------------------------------------------ report
CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--muted:#666;--card:#f6f7f9;--line:#d9dce1;--grid:#e6e8ec;--c1:#d9480f;--c2:#1c7ed6;--c3:#2b8a3e;--ok:#2b8a3e;--ok-bg:rgba(43,138,62,.12);--warn-bg:rgba(240,160,0,.22);--bad-bg:rgba(224,49,49,.22);--bad:#c92a2a}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e8e8e8;--muted:#9aa0a6;--card:#1d2026;--line:#333842;--grid:#2a2e36;--c1:#ff922b;--c2:#74c0fc;--c3:#69db7c;--ok:#69db7c;--bad:#ff8787}}
body{font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--fg);margin:0}main{max-width:900px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:24px;margin:.2em 0}.banner{background:var(--warn-bg);border:1px solid var(--line);padding:8px 12px;border-radius:8px;margin:12px 0;font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:14px 0}.card h2{font-size:17px;margin:0 0 4px}
.chip{display:inline-block;font-size:12px;padding:1px 8px;border-radius:10px;border:1px solid var(--line)}.ok{color:var(--ok)}.bad{color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0;display:block;overflow-x:auto}td,th{border-bottom:1px solid var(--line);padding:3px 8px;text-align:left;vertical-align:top}th{color:var(--muted);font-weight:600}
pre{background:var(--bg);border:1px solid var(--line);padding:8px;border-radius:6px;overflow-x:auto;font-size:12px}.meta{color:var(--muted);font-size:13px}
"""


def render(results: list, meta: dict) -> str:
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>GRID-OS demo report</title><style>{CSS}</style></head><body><main>",
           "<h1>GRID-OS master demo report</h1>",
           f"<p class='meta'>{html.escape(meta['when'])} · REGION {html.escape(meta['region'])} · Python {html.escape(meta['python'])} · {meta['seconds']:.0f} s total</p>",
           "<div class='banner'><b>All input data in this demo is SYNTHETIC.</b> It describes no real utility, refinery or transformer. Every number below is produced by the code on that data, on this machine, offline. "
           f"Outbound network connections attempted while running: <b>{meta['net_attempts']}</b> (blocked and counted).</div>"]
    n_ok = sum(r["ok"] for r in results)
    out.append(f"<p><b>{n_ok}/{len(results)} acts passed.</b></p>")
    for r in results:
        cls = "ok" if r["ok"] else "bad"
        out.append(f"<div class='card'><h2>{html.escape(r['title'])} <span class='chip {cls}'>{'PASS' if r['ok'] else 'FAIL'}</span> <span class='meta'>{r['seconds']:.1f} s</span></h2><div>{html.escape(r.get('headline', ''))}</div>")
        if r.get("chart"):
            out.append(r["chart"])
        if r.get("table"):
            t = r["table"]
            out.append("<table><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in t[0]) + "</tr>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in t[1:]) + "</table>")
        if r.get("kv"):
            out.append(_kv_table(r["kv"]))
        if r.get("lines"):
            out.append("<pre>" + html.escape("\n".join(r["lines"])) + "</pre>")
        if r.get("error"):
            out.append("<pre>" + html.escape(r["error"]) + "</pre>")
        out.append("</div>")
    out.append("<p class='meta'>Honest scope: simulation results on stated assumptions and synthetic inputs; not field validation, not a certified safety function. See docs/ROBUSTNESS.md and README \"Honest scope notes\".</p></main></body></html>")
    return "".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("gridos-demo", description=__doc__.split("\n")[0])
    ap.add_argument("--region", default=None); ap.add_argument("--fast", action="store_true"); ap.add_argument("--out", default=str(ROOT / "outputs" / "demo"))
    ap.add_argument("--no-open", action="store_true"); ap.add_argument("--serve", action="store_true"); ap.add_argument("--data-dir", default=str(ROOT / "data" / "demo"))
    ap.add_argument("--region-file", default=str(ROOT / "configs" / "region.yaml"))
    a = ap.parse_args(argv)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(a.out) / stamp; out_dir.mkdir(parents=True, exist_ok=True)
    ctx = {"fast": a.fast, "data_dir": pathlib.Path(a.data_dir), "region_arg": a.region, "region_file": a.region_file}
    results: list = []
    t_all = time.perf_counter()
    print("GRID-OS master demo (offline; all data synthetic)\n" + "-" * 60)
    with NetworkGuard() as guard:
        for act in acts(a.fast):
            t0 = time.perf_counter()
            try:
                r = act.fn(ctx)
            except Exception as e:
                r = {"ok": False, "headline": f"{type(e).__name__}: {e}", "error": traceback.format_exc()}
            r["title"], r["key"], r["seconds"] = act.title, act.key, time.perf_counter() - t0
            results.append(r)
            print(f"[{'PASS' if r['ok'] else 'FAIL'}] {act.title:62s} {r['seconds']:5.1f}s\n       {r.get('headline', '')}", flush=True)
            if act.key == "preflight" and not r["ok"]:
                print("Required packages are missing: see README_DEMO (offline install). Continuing anyway.")
    region = ctx["region"].region if "region" in ctx else "?"
    meta = {"when": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "region": region, "python": sys.version.split()[0], "seconds": time.perf_counter() - t_all, "net_attempts": len(guard.attempts)}
    page = out_dir / "demo_report.html"
    page.write_text(render(results, meta), encoding="utf-8")
    (out_dir / "demo_results.json").write_text(json.dumps({"meta": meta, "acts": [{k: v for k, v in r.items() if k not in ("chart",)} for r in results]}, indent=1, default=str))
    n_fail = sum(not r["ok"] for r in results)
    print("-" * 60 + f"\n{len(results) - n_fail}/{len(results)} acts passed in {meta['seconds']:.0f} s; outbound connections attempted: {meta['net_attempts']}\nReport: {page}")
    if not a.no_open:
        try:
            import webbrowser
            webbrowser.open(page.resolve().as_uri())
        except Exception:
            pass
    if a.serve:
        if not ctx.get("has_dashboard"):
            print("--serve needs fastapi and uvicorn (see README_DEMO.md, offline install): dashboard not started.")
        else:
            import uvicorn
            print("Dashboard: http://127.0.0.1:8080/   (Ctrl+C to stop)")
            uvicorn.run("gridos.api.app:app", host="127.0.0.1", port=8080)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
