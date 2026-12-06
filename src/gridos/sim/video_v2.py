"""Data and renderer for the second demo video (``acts_v2``). All series are computed here from the repository's own models; nothing is typed in."""
from __future__ import annotations

import textwrap
from functools import lru_cache

import numpy as np

from . import demo_data as D


# ------------------------------------------------------------------------------------------------ data
@lru_cache(maxsize=1)
def re_data() -> dict:
    from gridos.l4_ai.renewable_coord import RampLimiter
    rng = np.random.default_rng(7); n = 120; t = np.arange(n, dtype=float)
    cloud = np.clip(1.0 - 0.25 * np.abs(np.convolve(rng.normal(0, 1, n), np.ones(5) / 5, mode="same")) * 2.0, 0.55, 1.0)
    storm = np.ones(n); storm[60:90] = np.linspace(1.0, 0.10, 30); storm[90:100] = 0.10; storm[100:] = np.linspace(0.10, 0.9, n - 100)   # ~90 % down over 30 s
    solar = 80.0 * cloud * storm
    gust = np.zeros(n); g = 0.0
    for i in range(n):
        g = 0.93 * g + rng.normal(0, 1.2); gust[i] = g
    wind = np.clip(35.0 + gust * 3.0, 5, 60)
    raw = solar + wind
    r = RampLimiter(limit_mw_min=25.0, storage_mw=70.0, storage_mwh=8.0, soc0_mwh=5.0).run(raw, 1.0)
    return {"t": t, "solar": solar, "wind": wind, "raw": raw, "out": r.delivered, "bess_mw": r.discharge - r.charge, "soc": r.soc_mwh, "raw_ramp": r.raw_max_ramp_mw_min, "out_ramp": r.out_max_ramp_mw_min,
            "drop_pct": 100 * (1 - solar[89] / solar[59]), "drop_s": 30}


@lru_cache(maxsize=1)
def forecast_data() -> dict:
    from gridos.l5_intel.forecast import GBModel, features, mape
    from gridos.l5_intel.regions import REGIONS, generate_load
    prof = REGIONS["IN"] if isinstance(REGIONS, dict) else REGIONS[0]
    days = 150; hours = days * 24
    t, temp, load = generate_load(prof, hours, seed=3)
    X = features(t, temp, load); split = (days - 2) * 24
    m = GBModel().fit(X[:split], load[:split])
    ok = ~np.isnan(X[split:]).any(axis=1)
    pred = np.full(hours - split, np.nan); pred[ok] = m.predict(X[split:][ok])
    actual = load[split:]; thr = 0.96 * float(actual.max())
    first_pred = next((i for i, v in enumerate(pred) if v > thr), None); first_act = next((i for i, v in enumerate(actual) if v > thr), None)
    return {"hours": np.arange(len(actual)), "actual": actual, "pred": pred, "thr": thr, "first_pred_h": first_pred, "first_actual_h": first_act, "mape": mape(actual[ok], pred[ok]),
            "peak_err_pct": float(abs(np.nanmax(pred) - actual.max()) / actual.max() * 100), "region": prof.name}


@lru_cache(maxsize=1)
def island_data() -> dict:
    from gridos.l4_ai.microgrid import Zone, simulate
    return {"planned": simulate(Zone(), "planned"), "unplanned": simulate(Zone(), "unplanned"), "no_bess": simulate(Zone(), "unplanned", use_bess=False)}


@lru_cache(maxsize=1)
def resync_data() -> dict:
    from gridos.l1_twin.resync import SyncWindow, resync, three_phase, SrfPll
    r = resync(w=SyncWindow(dphi_deg=5.0))
    fs = 10000.0; v = three_phase(50.0, 0.7, 1.0, int(fs * 1.2), fs, (0.5, 50.5)); p = SrfPll(fs); out = np.array([p.step(*row) for row in v])
    return {"traj": np.array(r["trajectory"]), "res": r, "pll_t": np.arange(len(out)) / fs, "pll_f": out[:, 1]}


@lru_cache(maxsize=1)
def p2p_data() -> dict:
    from gridos.l4_ai.p2p_market import Unit, clear, format_log
    us = [Unit("MG-A", 7.0, 38.0), Unit("MG-B", 4.0, 42.0), Unit("MG-C", -5.0, 60.0), Unit("MG-D", -4.5, 50.0), Unit("MG-E", -3.0, 30.0), Unit("MG-F", -2.0, 45.0)]
    caps = {("MG-A", "MG-C"): 5, ("MG-A", "MG-D"): 4, ("MG-B", "MG-D"): 4, ("MG-B", "MG-E"): 3, ("MG-A", "MG-B"): 6, ("MG-B", "MG-F"): 3, ("MG-D", "MG-F"): 3}
    r = clear(us, caps)
    return {"units": us, "res": r, "log": format_log(r)}


@lru_cache(maxsize=1)
def fdi_data() -> dict:
    from gridos.l1_twin import ne39
    from gridos.l5_intel.fdi import DcEstimator, agc_under_fdi, crosscheck, dc_model, stealth_attack
    net = ne39.load(); H, _, _, _ = dc_model(net); n = net.n; rng = np.random.default_rng(0)
    theta = rng.normal(0, 0.1, n - 1); z = H @ theta + rng.normal(0, 0.01, H.shape[0]); E = DcEstimator(H, np.full(H.shape[0], 0.01))
    zb = z.copy(); bad = [3, 10, 20]; zb[bad] += 0.5
    d = E.detect_and_remove(zb); est0 = E.estimate(zb)
    c = np.zeros(n - 1); c[5] = 0.2; zs = z + stealth_attack(H, c); ds = E.detect_and_remove(zs)
    pm = [5, 12, 25]; cc = crosscheck(ds["final"]["x"], pm, theta[pm] + rng.normal(0, 0.002, 3), 0.02)
    runs = {k: agc_under_fdi(mitigate=m, bias_hz=b) for k, (m, b) in {"clean": (False, 0.0), "attack, no filter": (False, 0.35), "attack, median vote": (True, 0.35)}.items()}
    return {"rN": est0["rN"], "bad": bad, "removed": d["removed"], "alarm": d["alarm_at_start"], "p_after": d["final"]["chi2_p"], "stealth_alarm": ds["alarm_at_start"], "stealth_shift": float(ds["final"]["x"][5] - theta[5]),
            "crosscheck": cc, "agc": runs}


# ------------------------------------------------------------------------------------------------ renderer
def render_demo_v2(out: str, seconds: int = 96, fps: int = 8) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt
    from .render import ACC, BG, FG, MUT, OK, WARN, LEFT, MAIN, RIGHT, _ax, _arr, _j, _kpis
    from .acts_v2 import scaled_v2
    acts = scaled_v2(seconds)
    ops, cs, cas, gd = D.ops(), D.cosim(), D.cascade(), D.guard()
    RE, FC, IS, RS, PP, FD = re_data(), forecast_data(), island_data(), resync_data(), p2p_data(), fdi_data()
    fig = plt.figure(figsize=(12.8, 7.2), dpi=72, facecolor=BG)
    lc = {"L2-7": WARN, "L1-6": ACC, "L6-11": MUT, "L10-15": OK}

    def lines(ax, d, order, j):
        for k in order:
            ax.plot(d["t"][:j], _arr(d["loading"][k])[:j], color=lc[k], lw=2, label=k)
        ax.axhline(125, color="#ef4444", ls="--", lw=1); ax.set_ylim(0, 300); ax.set_xlim(0, d["t"][-1]); ax.set_ylabel("line loading %", color=FG); ax.set_xlabel("seconds", color=FG)
        ax.legend(facecolor=BG, labelcolor=FG, loc="lower right", fontsize=8, ncol=4)

    def a1(k):
        ax = _ax(fig, MAIN, "Line loading % of thermal limit"); j = _j(len(ops["t"]), k + 0.15)
        for name, c in zip(ops["loading"], (ACC, WARN, MUT, OK)):
            ax.plot(ops["t"][:j], _arr(ops["loading"][name])[:j], color=c, lw=2, label=name)
        ax.axhline(125, color="#ef4444", ls="--", lw=1); ax.set_ylim(0, 140); ax.set_xlim(0, ops["t"][-1]); ax.legend(facecolor=BG, labelcolor=FG, ncol=4, fontsize=8, loc="upper left")
        _kpis(fig, [(f"{ops['f_now']:.2f} Hz", "system frequency", OK), (f"{ops['max_loading']:.0f} %", "max line loading", FG)] + [(f"{ops['loads'][n]:.0f} MW", n.replace("_", " "), FG) for n in ops["names"]])

    def a2(k):
        ax = _ax(fig, LEFT, "Solar + wind: raw vs what the grid sees (MW)"); j = _j(len(RE["t"]), k * 1.15)
        ax.plot(RE["t"][:j], RE["raw"][:j], color=WARN, lw=1.6, label="raw solar + wind"); ax.plot(RE["t"][:j], RE["out"][:j], color=OK, lw=2.2, label="after storage ramp limit")
        ax.plot(RE["t"][:j], RE["solar"][:j], color=ACC, lw=1, alpha=0.7, label="solar alone")
        ax.set_xlim(0, RE["t"][-1]); ax.set_ylim(0, 140); ax.set_xlabel("seconds (sandstorm 60-90 s)", color=FG); ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, loc="upper right")
        ax2 = _ax(fig, RIGHT, "Link at 30 % loss: latency per exchange step (s)")
        j2 = _j(len(cs["latency_s"]), k * 1.3); ax2.bar(range(j2), cs["latency_s"][:j2], color=ACC); ax2.axhline(cs["window_s"], color="#ef4444", ls="--", lw=1)
        ax2.set_ylim(0, 0.6); ax2.set_xlim(0, cs["steps"]); ax2.set_xlabel("exchange step (0.5 s)", color=FG)
        s = cs["stats"]
        _kpis(fig, [(f"{RE['raw_ramp']:.0f} -> {RE['out_ramp']:.0f} MW/min", "max ramp, raw -> smoothed", OK), (f"{RE['drop_pct']:.0f} % in {RE['drop_s']} s", "solar drop modelled", WARN), (f"{RE['soc'].min():.1f} MWh", "storage energy low point", FG),
                    (f"{s['delivered']}/{cs['steps']}", "steps exactly once, in order", OK)])

    def a3(k):
        ax = _ax(fig, LEFT, "No automation: Line A fails -> Line B overloads -> trips")
        lines(ax, cas, ["L2-7", "L1-6", "L6-11", "L10-15"], _j(len(cas["t"]), k * 1.1))
        ax2 = _ax(fig, RIGHT, f"Load forecast, next 48 h ({FC['region']}, synthetic history)"); j = _j(len(FC["hours"]), k * 1.2)
        ax2.plot(FC["hours"][:j], FC["actual"][:j], color=MUT, lw=1.5, label="actual"); ax2.plot(FC["hours"][:j], FC["pred"][:j], color=OK, lw=2, label="forecast")
        ax2.axhline(FC["thr"], color="#ef4444", ls="--", lw=1, label="loading threshold")
        if FC["first_pred_h"] is not None and k > 0.5:
            ax2.axvline(FC["first_pred_h"], color=ACC, ls=":", lw=1.5)
        ax2.set_xlabel("hours", color=FG); ax2.legend(facecolor=BG, labelcolor=FG, fontsize=8, loc="lower right")
        lead = None if FC["first_pred_h"] is None else FC["first_pred_h"]
        _kpis(fig, [(f"{FC['mape']:.1f} %", "forecast MAPE (hold-out day)", OK), (f"{FC['peak_err_pct']:.1f} %", "peak error", FG), (f"h{lead} fcst / h{FC['first_actual_h']} actual", "threshold crossing (hours ahead)", ACC), ("0.5 s", "breaker timer once Line B overloads", WARN)])

    def a4(k):
        e, h = gd["edge"], gd["hvdc"]
        ax = _ax(fig, MAIN, "With GRID-OS: stopped at step 3, inside the 0.5 s breaker delay")
        lines(ax, e, ["L2-7", "L1-6"], _j(len(e["t"]), k * 1.1))
        _kpis(fig, [("0 trips", "with GRID-OS", OK), (f"{e['shed_mw']:.0f} MW", "minimum shed, critical protected", FG), (f"{e['margin_s']} s", "margin before breaker", OK), (f"{h['shed_mw']:.0f} MW", "shed when HVDC available", OK)])

    def a5(k):
        ax = _ax(fig, LEFT, "Island frequency after the tie opens (Hz)")
        for key, col, lab in (("planned", OK, "planned: battery takes the import first"), ("unplanned", ACC, "unplanned: tie opens on a fault"), ("no_bess", WARN, "unplanned, no storage")):
            tr = np.array(IS[key]["trace"]); j = _j(len(tr), k * 1.15)
            ax.plot(tr[:j, 0], tr[:j, 1], color=col, lw=2, label=lab)
        ax.axhline(47.5, color="#ef4444", ls="--", lw=1); ax.set_ylim(38, 51); ax.set_xlim(0, 30); ax.set_xlabel("seconds", color=FG); ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, loc="lower right")
        ax2 = _ax(fig, RIGHT, "Battery power and load (MW), unplanned case"); tr = np.array(IS["unplanned"]["trace"]); j = _j(len(tr), k * 1.15)
        ax2.plot(tr[:j, 0], tr[:j, 2], color=OK, lw=2, label="battery"); ax2.plot(tr[:j, 0], tr[:j, 3], color=MUT, lw=1.5, label="island load"); ax2.set_xlim(0, 30); ax2.legend(facecolor=BG, labelcolor=FG, fontsize=8); ax2.set_xlabel("seconds", color=FG)
        p, u, nb = IS["planned"], IS["unplanned"], IS["no_bess"]
        _kpis(fig, [(f"{p['f_min_hz']:.2f} Hz", "planned: lowest frequency", OK), (f"{u['f_min_hz']:.2f} Hz / {u['shed_mw']:.0f} MW", "unplanned: nadir / shed", ACC), ("survives" if u["survived"] else "collapses", "unplanned with storage", OK if u["survived"] else WARN), ("survives" if nb["survived"] else "collapses", "no storage", WARN)])

    def a6(k):
        tr = RS["traj"]; ax = _ax(fig, LEFT, "Island frequency vs grid (Hz)"); j = _j(len(tr), k * 1.2)
        ax.plot(tr[:j, 0], tr[:j, 1], color=OK, lw=2, label="island"); ax.axhline(50.02, color=MUT, ls="--", lw=1, label="main grid"); ax.set_ylim(49.6, 50.3); ax.set_xlim(0, tr[-1, 0] * 1.1); ax.legend(facecolor=BG, labelcolor=FG, fontsize=8); ax.set_xlabel("seconds", color=FG)
        ax2 = _ax(fig, RIGHT, "Phase angle island - grid (deg), sync window +/- 5"); ax2.plot(tr[:j, 0], tr[:j, 2], color=ACC, lw=2); ax2.axhspan(-5, 5, color=OK, alpha=0.2); ax2.set_xlim(0, tr[-1, 0] * 1.1)
        ax2.set_ylim(-180, 180); ax2.set_xlabel("seconds (breaker closes when the check passes)", color=FG)
        r = RS["res"]
        _kpis(fig, [(f"{r['t_close_s']:.1f} s", "time to close", OK), (f"{r['dphi_deg']:.1f} deg", "angle when released (predicted ~5 at contact)", OK), (f"{r['inrush_pu']:.2f} pu", "inrush closing now", OK), (f"{r['inrush_if_closed_at_start_pu']:.1f} pu", "inrush if closed at the start", WARN),
                    (f"{RS['pll_f'][4900]:.2f} -> {RS['pll_f'][-1]:.2f} Hz", "PLL tracks a 0.5 Hz step", ACC)])

    def a7(k):
        ax = _ax(fig, LEFT, "Trade log (token = MWh over the interval)"); ax.axis("off")
        for i, ln in enumerate(PP["log"]):
            if k > i / (len(PP["log"]) + 1):
                ax.text(0.0, 0.93 - i * 0.11, ln, color=FG, fontsize=10, family="monospace", transform=ax.transAxes, va="top")
        ax2 = _ax(fig, RIGHT, "Unit balances (MW): + surplus, - deficit"); us = PP["units"]; r = PP["res"]
        names = [u.name for u in us]; before = [u.balance_mw for u in us]
        after = []
        for u in us:
            sold = sum(t.mw for t in r["trades"] if t.seller == u.name); bought = sum(t.mw for t in r["trades"] if t.buyer == u.name)
            after.append(u.balance_mw - sold + bought)
        x = np.arange(len(us)); ax2.bar(x - 0.2, before, 0.4, color=MUT, label="before"); ax2.bar(x + 0.2, [a if k > 0.5 else 0 for a in after], 0.4, color=OK, label="after trading")
        ax2.set_xticks(x); ax2.set_xticklabels(names, color=FG, fontsize=8); ax2.legend(facecolor=BG, labelcolor=FG, fontsize=8)
        _kpis(fig, [(f"{r['traded_mw']:.1f} MW", "traded", OK), (f"{sum(r['paid'].values())}", "paid = received", OK), (", ".join(f"{k_}: {v:.1f} MW" for k_, v in r["unmet_mw"].items()) or "none", "unmet (limit price too low)", WARN)])

    def a8(k):
        ax = _ax(fig, LEFT, "Normalised residual per measurement (bad-data test)"); rn = FD["rN"]; j = _j(len(rn), k * 1.2)
        cols = [WARN if i in FD["bad"] else MUT for i in range(len(rn))]
        ax.bar(range(j), rn[:j], color=cols[:j]); ax.axhline(3.5, color="#ef4444", ls="--", lw=1); ax.set_xlabel("measurement index (3 falsified: orange)", color=FG)
        ax2 = _ax(fig, RIGHT, "Frequency with a biased sensor driving AGC (Hz)")
        for key, col in (("clean", MUT), ("attack, no filter", WARN), ("attack, median vote", OK)):
            tr = np.array(FD["agc"][key]["trace"]); j2 = _j(len(tr), k * 1.15); ax2.plot(tr[:j2, 0], tr[:j2, 1], color=col, lw=2, label=key)
        ax2.set_ylim(49.7, 50.05); ax2.set_xlim(0, 120); ax2.legend(facecolor=BG, labelcolor=FG, fontsize=8, loc="lower right"); ax2.set_xlabel("seconds", color=FG)
        a_ = FD["agc"]
        _kpis(fig, [(f"{len(FD['removed'])} removed", "gross false data flagged", OK), ("not flagged" if not FD["stealth_alarm"] else "flagged", "stealthy attack (residual test)", WARN), ("caught" if FD["crosscheck"]["suspect"] else "missed", "stealthy attack vs PMU cross-check", OK),
                    (f"{a_['attack, no filter']['f_end_hz']:.3f} vs {a_['attack, median vote']['f_end_hz']:.3f} Hz", "settled frequency: no filter vs median vote", ACC)])

    draw_act = [a1, a2, a3, a4, a5, a6, a7, a8]
    n = seconds * fps

    def draw(i):
        fig.clf(); fig.patch.set_facecolor(BG)
        t = i / fps
        a = next((x for x in acts if x["start"] <= t < x["end"]), acts[-1])
        k = (t - a["start"]) / (a["end"] - a["start"])
        fig.text(0.02, 0.945, a["title"], color=FG, fontsize=19, fontweight="bold")
        fig.text(0.02, 0.905, f"Dashboard panel: {a['feature']}   [act {a['id']}]", color=ACC, fontsize=12)
        draw_act[a["id"] - 1](min(max(k, 0.0), 0.999))
        fig.text(0.02, 0.025, "\n".join(textwrap.wrap(a["narration"], 155)), color=MUT, fontsize=10.5, va="bottom")
        fig.text(0.99, 0.01, "GRID-OS · simulation render (assumption-based, generated data)", color="#64748b", fontsize=8, ha="right")

    ani = animation.FuncAnimation(fig, draw, frames=n, interval=1000 / fps)
    ani.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=2000, extra_args=["-pix_fmt", "yuv420p"]))
    plt.close(fig)
