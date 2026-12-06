"""8-act video. Act boundaries and narration come from acts.ACT_SCRIPT — the same list the dashboard's Demo mode uses — and
every act draws the data of its dashboard panel (demo_data), so video and dashboard cannot drift apart."""
from __future__ import annotations

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from . import demo_data as D
from .acts import scaled

BG, FG, ACC, WARN, OK, MUT = "#0b1220", "#e8eef9", "#38bdf8", "#f97316", "#22c55e", "#8aa0c0"
MAIN = [0.07, 0.30, 0.90, 0.52]
LEFT = [0.07, 0.30, 0.43, 0.52]
RIGHT = [0.55, 0.30, 0.42, 0.52]


def _ax(fig, rect, title=""):
    ax = fig.add_axes(rect)
    ax.set_facecolor(BG); ax.set_title(title, color=FG, fontsize=11.5, loc="left")
    for sp in ax.spines.values(): sp.set_color("#334155")
    ax.tick_params(colors=FG, labelsize=9)
    return ax


def _j(n, k):
    return max(2, int(n * min(max(k, 0.0), 1.0)))


def _kpis(fig, items, y=0.115):
    n = len(items)
    for i, (v, l, c) in enumerate(items):
        fig.text(0.05 + i * (0.92 / n), y + 0.03, v, color=c, fontsize=16 if n <= 4 else 13, fontweight="bold")
        fig.text(0.05 + i * (0.92 / n), y, l, color=MUT, fontsize=8.5)


def _arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def render_demo(out: str, seconds: int = 120, fps: int = 10) -> None:
    acts = scaled(seconds)
    ops, cs, cas, gd, vh, hv, pr, ad, rp = (D.ops(), D.cosim(), D.cascade(), D.guard(), D.voltage_hvdc(), D.hvdc(), D.protection(),
                                            D.adequacy(), D.replay())
    fig = plt.figure(figsize=(12.8, 7.2), dpi=72, facecolor=BG)
    lc = {"L2-7": WARN, "L1-6": ACC, "L6-11": MUT, "L10-15": OK}

    def lines(ax, d, order, j):
        for k in order:
            ax.plot(d["t"][:j], _arr(d["loading"][k])[:j], color=lc[k], lw=2, label=k)
        ax.axhline(125, color="#ef4444", ls="--", lw=1); ax.set_ylim(0, 300); ax.set_xlim(0, d["t"][-1]); ax.set_ylabel("line loading %", color=FG)
        ax.set_xlabel("seconds", color=FG); ax.legend(facecolor=BG, labelcolor=FG, loc="lower right", fontsize=8, ncol=4)

    def steps(ax, st, k):
        for i, s in enumerate(st):
            if k > (i + 1) / (len(st) + 1):
                t = "–" if s["t"] is None else f"{s['t']:.1f}s"
                ax.text(0.5, 0.95 - i * 0.075, f"STEP {s['step']}  t={t}  {s['name']}", transform=ax.transAxes, color=WARN if i < 2 else FG, fontsize=11, va="top", fontweight="bold")

    def a1(k):
        ax = _ax(fig, MAIN, "Line loading % of thermal limit"); j = _j(len(ops["t"]), k + 0.15)
        for name, c in zip(ops["loading"], (ACC, WARN, MUT, OK)):
            ax.plot(ops["t"][:j], _arr(ops["loading"][name])[:j], color=c, lw=2, label=name)
        ax.axhline(125, color="#ef4444", ls="--", lw=1); ax.set_ylim(0, 140); ax.set_xlim(0, ops["t"][-1]); ax.legend(facecolor=BG, labelcolor=FG, ncol=4, fontsize=8, loc="upper left")
        _kpis(fig, [(f"{ops['f_now']:.2f} Hz", "system frequency", OK), (f"{ops['max_loading']:.0f} %", "max line loading", FG)] + [(f"{ops['loads'][n]:.0f} MW", n.replace("_", " "), FG) for n in ops["names"]])

    def a2(k):
        ax = _ax(fig, LEFT, "Built-in link model: 30 % loss + dup + reorder + corruption")
        j = _j(len(cs["latency_s"]), k * 1.3); ax.bar(range(j), cs["latency_s"][:j], color=ACC); ax.axhline(cs["window_s"], color="#ef4444", ls="--", lw=1)
        ax.set_ylim(0, 0.6); ax.set_xlim(0, cs["steps"]); ax.set_xlabel("exchange step (0.5 s)", color=FG); ax.set_ylabel("latency s", color=FG)
        n3 = cs.get("ns3")
        ax2 = _ax(fig, RIGHT, "Real ns-3 link: 25 ms delay, 30 % packet loss" if n3 else "ns-3 not available")
        if n3:
            j = _j(len(n3["latency_s"]), k * 1.3); ax2.bar(range(j), n3["latency_s"][:j], color=OK); ax2.axhline(0.5, color="#ef4444", ls="--", lw=1)
            ax2.set_ylim(0, 0.6); ax2.set_xlim(0, len(n3["latency_s"])); ax2.set_xlabel("exchange step (0.5 s)", color=FG)
        s, c = cs["stats"], cs["comms_down"]
        items = [(f"{s['delivered']}/{cs['steps']}", "exactly once, in order", OK), (str(s["retransmissions"]), "retransmissions", FG), (f"edge {c['edge_trips']} / central {c['central_trips']}", "trips, control path DOWN", OK if k > 0.5 else MUT)]
        if n3:
            items += [(f"{n3['stats']['delivered']}/40", "steps over ns-3", OK), (f"{n3['central_trips']['10%']} / {n3['central_trips']['30%']} / {n3['central_trips']['down']}", "central trips: ns-3 10 % / 30 % loss / down (edge: 0)", WARN if k > 0.7 else MUT)]
        _kpis(fig, items)

    def a3(k):
        ax = _ax(fig, MAIN, "Without automation: Line A fails → Line B overloads → breaker trips")
        lines(ax, cas, ["L2-7", "L1-6", "L6-11", "L10-15"], _j(len(cas["t"]), k * 1.1)); steps(ax, cas["steps"], k)
        _kpis(fig, [(f"{len(cas['trips'])} trip", "Line B breaker", WARN), (f"{cas['lost_mw']:.0f} MW", "load lost", WARN), ("north zone", "blacked out", WARN)] if k > 0.7 else [("…", "cascade developing", MUT)])

    def a4(k):
        e, h = gd["edge"], gd["hvdc"]
        ax = _ax(fig, MAIN, "With GRID-OS: stopped at step 3, inside the 0.5 s breaker delay")
        lines(ax, e, ["L2-7", "L1-6"], _j(len(e["t"]), k * 1.1)); steps(ax, e["steps"], k)
        _kpis(fig, [("0 trips", "with GRID-OS", OK), (f"{e['shed_mw']:.0f} MW", "minimum shed, critical protected", FG), (f"{e['margin_s']} s", "margin before breaker", OK), (f"{h['shed_mw']:.0f} MW", "shed when HVDC available", OK)])

    def a5(k):
        ax = _ax(fig, MAIN, "Minimum bus voltage under a heavy-load ramp (pu)")
        j = _j(len(vh["t"]), k * 1.15)
        ax.plot(vh["t"][:j], _arr(vh["vmin_off"])[:j], color=WARN, lw=2, label="no control")
        ax.plot(vh["t"][:j], _arr(vh["vmin_on"])[:j], color=OK, lw=2, label="OLTC + shunts")
        ax.plot(vh["t"][:j], _arr(vh["vmin_oel"])[:j], color=ACC, lw=2, label="+ inverse-time over-excitation limiter")
        if vh["oel_active_t"]:
            ax.axvline(min(vh["oel_active_t"]), color=ACC, ls=":", lw=1)
        ax.set_ylim(0.6, 1.0); ax.set_xlim(0, 60); ax.legend(facecolor=BG, labelcolor=FG, loc="lower right"); ax.set_xlabel("seconds (dotted = limiter acts)", color=FG)
        _kpis(fig, [(f"{vh['worst_off']:.2f} → {vh['worst_on']:.2f}", "worst voltage pu, control off → on", OK), (f"{vh['tap_moves']} / {vh['shunt_switchings']}", "tap steps / shunt switchings", FG),
                    (f"{vh['v_oel_early']:.2f} → {vh['v_oel_after']:.2f}", "with limiter: held, then runback pu", ACC), (str(vh["avr_limit_events"]), "AVR reactive-limit events", FG)])

    def a6(k):
        c = hv["cases"]["dc_fault"]
        ax = _ax(fig, LEFT, "DC pole-to-pole fault: link power (MW)")
        j = _j(len(c["t"]), k * 1.2); ax.plot(c["t"][:j], _arr(c["p_b"])[:j], color=WARN, lw=2); ax.set_ylim(-130, 130); ax.set_xlim(0, c["t"][-1]); ax.set_xlabel("seconds", color=FG)
        ax.text(0.5, 0.08, "blocked in 0.2 ms · dwell 0.1 s · ramped restart", transform=ax.transAxes, color=MUT, fontsize=9, ha="center")
        ax2 = _ax(fig, RIGHT, "Weak-area frequency after a demand surge (Hz)")
        j2 = _j(len(hv["t"]), k * 1.2)
        for key, col, lab in (("const", WARN, "constant power"), ("support", OK, "frequency support"), ("fault", "#ef4444", "support + DC fault at the nadir")):
            ax2.plot(hv["t"][:j2], _arr(hv["fB"][key])[:j2], color=col, lw=2, label=lab)
        ax2.set_ylim(48.6, 50.2); ax2.set_xlim(0, hv["t"][-1]); ax2.legend(facecolor=BG, labelcolor=FG, fontsize=8, loc="lower right"); ax2.set_xlabel("seconds", color=FG)
        n = hv["nadir_hz"]
        _kpis(fig, [(f"{n['const']:.2f} Hz", "constant power", WARN), (f"{n['support']:.2f} Hz", "frequency support", OK), (f"{n['epc']:.2f} Hz", "+ emergency power", OK), (f"{n['fault']:.2f} Hz", "DC fault at the nadir", "#ef4444"), (f"{hv['p_during_fault_mw']:.0f} MW", "link power during the fault", FG)])

    def a7(k):
        a, b = pr["with_ufls"], pr["without_ufls"]
        ax = _ax(fig, MAIN, "Island frequency after losing a large unit (calm day, low renewables)")
        j = _j(len(pr["t"]), k * 1.1)
        ax.plot(pr["t"][:j], _arr(b["f"])[:j], color=WARN, lw=2, label="without UFLS: machines trip at 47.5 Hz"); ax.plot(pr["t"][:j], _arr(a["f"])[:j], color=OK, lw=2, label="with UFLS ladder first")
        ax.axhline(47.5, color="#ef4444", ls="--", lw=1); ax.set_ylim(44, 50.5); ax.set_xlim(0, pr["t"][-1]); ax.legend(facecolor=BG, labelcolor=FG, loc="lower right"); ax.set_xlabel("seconds", color=FG)
        _kpis(fig, [("survives" if not a["blackout"] else "blackout", "with UFLS first", OK), (f"{len(a['gen_trips'])} trips", "machines tripped", OK), (f"{a['shed_mw']:.0f} MW", "shed by UFLS", FG), ("blackout" if b["blackout"] else "survives", "without UFLS", WARN), (f"{len(b['gen_trips'])} trips", "machines on under-frequency", WARN)])

    def a8(k):
        ax = _ax(fig, LEFT, "Your capacity/limit data: area-2 frequency, unit lost at 2 s")
        j = _j(len(ad["t"]), k * 1.1)
        ax.plot(ad["t"][:j], _arr(ad["f_none"])[:j], color=WARN, lw=2, label="no automation"); ax.plot(ad["t"][:j], _arr(ad["f_gos"])[:j], color=OK, lw=2, label="GRID-OS adequacy guard")
        ax.axhline(50, color="#475569", lw=1); ax.set_ylim(48.5, 50.3); ax.set_xlim(0, ad["t"][-1]); ax.legend(facecolor=BG, labelcolor=FG, fontsize=8, loc="lower right"); ax.set_xlabel("seconds", color=FG)
        ax2 = _ax(fig, RIGHT, "Status sequence vs your timeline CSV"); ax2.axis("off")
        lines_ = ["reference : " + " → ".join(s.replace("_", " ").title() for s in rp["sequence"][:5]).replace("Load Spike Area 1", "Spike A1").replace("Cascade Risk Detected", "Risk").replace("Breaker Trip Act 3", "Act 3"),
                  "simulated : same sequence" if rp["same_sequence"] else "simulated : DIFFERENT", "",
                  f"derating in your file: x{ad['derating']['implied_multiplier']} (30 % reduction)",
                  f"max line loading in your data: {ad['max_line_pct']:.0f} % — limits never exceeded",
                  f"N-1 insecure only at t = {ad['insecure_at'][0]} s (50 MW reserve < 140 MW unit)",
                  f"risk-score calibration: corr {ad['risk_model']['corr']}, MAE {ad['risk_model']['mae']}",
                  f"GRID-OS acts at {ad['grid_os']['first_action_s']} s — before the unit trip"]
        for i, t in enumerate(lines_):
            if k > i / (len(lines_) + 1):
                ax2.text(0.0, 0.95 - i * 0.12, t, color=FG if i not in (1,) else OK, fontsize=10.5, transform=ax2.transAxes, va="top")
        _kpis(fig, [(f"{ad['grid_os']['nadir_hz']} vs {ad['none']['nadir_hz']} Hz", "nadir GRID-OS vs none", OK), (f"{ad['grid_os']['guard_mw']} MW", "GRID-OS shed (priority-ordered)", FG), (f"{ad['none']['ufls_mw']} MW", "blind UFLS shed without it", WARN), (f"{ad['reference_shed_mw']} MW", "shed in your reference CSV", MUT)])

    draw_act = [a1, a2, a3, a4, a5, a6, a7, a8]
    n = seconds * fps

    def draw(i):
        fig.clf(); fig.patch.set_facecolor(BG)
        t = i / fps
        a = next((x for x in acts if x["start"] <= t < x["end"]), acts[-1])
        k = (t - a["start"]) / (a["end"] - a["start"])
        fig.text(0.02, 0.945, a["title"], color=FG, fontsize=19, fontweight="bold")
        fig.text(0.02, 0.905, f"Dashboard panel: {a['feature']}   [Demo mode → act {a['id']}]", color=ACC, fontsize=12)
        draw_act[a["id"] - 1](min(max(k, 0.0), 0.999))
        fig.text(0.02, 0.025, "\n".join(textwrap.wrap(a["narration"], 155)), color=MUT, fontsize=10.5, va="bottom")
        fig.text(0.99, 0.01, "GRID-OS · PRIME · simulation render (assumption-based demo data)", color="#64748b", fontsize=8, ha="right")

    ani = animation.FuncAnimation(fig, draw, frames=n, interval=1000 / fps)
    ani.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=2400, extra_args=["-pix_fmt", "yuv420p"]))
    plt.close(fig)
