"""Scenario on the user's area-level data: peak demand eats the derated capacity (50 MW reserve at t = 2.0 s) and the
largest unit in the central hub is lost. Compares (a) no automation — UFLS ladder + generator protection only — with
(b) GRID-OS adequacy guard: restore N-1 security by shedding the *minimum* priority-ordered load before the unit goes.
Demand replays the user's CSV up to `hold_demand_after_s`, then holds. Generation follows demand (feed-forward in each
area); AGC with tie-line bias and governors handle the rest. Line flows are the dynamic AC tie flows of the swing model.
"""
from __future__ import annotations

import numpy as np

from gridos.common.types import GenKind, Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Generator, LoadBlock
from gridos.l1_twin.gridspec_v2 import (fit_risk_model, load_area_spec, load_area_timeline, load_assumptions_v2, logistic_risk)
from gridos.l1_twin.multiarea import MultiAreaSystem
from gridos.l4_ai.agc import AGC, distribute
from gridos.l4_ai.edge_agent import EdgeAgent
from gridos.l4_ai.gen_protection import GeneratorProtection


class AdequacyGuard:
    """Edge guard: keep (online derated capacity - demand) >= largest online unit + margin; shed the least important
    blocks, in the most heavily utilised area first; restore once the margin is comfortable.
    v0.8 policy (default): shed by feeder (finer than a whole block), do not shed for a SECOND hypothetical loss once a unit is already gone (UFLS covers
    that), exclude dark areas from the demand it protects, restore several feeders per hold interval, against plain adequacy after the loss.
    The v0.7 policy (`guard_policy='v07'`) sheds whole blocks, re-secures N-1 after every loss and restores one block at a time."""

    def __init__(self, areas: dict, margin_mw: float, restore_hold_s: float = 3.0, period_s: float = 0.1, feeders: int = 1,
                 resecure_after_loss: bool = True, min_overshoot: bool = False, batch_mw: float = 25.0, relaxed_restore_after_loss: bool = False):
        self.areas, self.margin, self.hold, self.period = areas, margin_mw, restore_hold_s, period_s
        self.resecure, self.min_overshoot, self.batch_mw = resecure_after_loss, min_overshoot, batch_mw        # batch_mw small + one block at a time reproduces v0.7
        self.relaxed = relaxed_restore_after_loss              # after the loss has happened, restore against plain adequacy (cap - margin), not with the extra 25 MW N-1 comfort
        self._cap0: float | None = None
        if feeders > 1:                                   # shed by feeder: every non-critical block is a bundle of `feeders` equal feeders (finer granularity)
            for a in areas.values():
                new = []
                for b in a.loads:
                    if b.priority == Priority.CRITICAL:
                        new.append(b)
                        continue
                    for i in range(feeders):
                        new.append(LoadBlock(f"{b.name}#{i}", b.p_mw / feeders, b.priority))
                a.loads = new
        self.shed: list = []
        self.steps: list = []
        self._next, self._ok_since = 0.0, None
        self.t_first: float | None = None

    @staticmethod
    def _cover(blocks: list, deficit: float) -> list:
        """Priority-respecting minimal-overshoot cover: take whole classes from the least important one upward until the pool can cover the deficit, then
        keep the cheapest subset (greedy from the smallest, then drop what is not needed)."""
        pool, chosen = [], []
        for pr in sorted({int(b.priority) for b in blocks}, reverse=True):
            pool += [b for b in blocks if int(b.priority) == pr]
            if sum(b.p_mw for b in pool) >= deficit:
                break
        if sum(b.p_mw for b in pool) < deficit:
            return pool
        pool.sort(key=lambda b: (-int(b.priority), b.p_mw))
        got = 0.0
        for b in sorted(pool, key=lambda b: (-int(b.priority), -b.p_mw)):      # largest first of the least important class
            if got >= deficit:
                break
            chosen.append(b); got += b.p_mw
        for b in sorted(list(chosen), key=lambda b: -b.p_mw):                    # drop any block whose removal still covers the deficit
            if got - b.p_mw >= deficit:
                chosen.remove(b); got -= b.p_mw
        return chosen

    def metrics(self):
        cap = sum(g.p_max for a in self.areas.values() if a.energized for g in a.generators if g.online and g.synchronous)
        unit = max((g.p_max for a in self.areas.values() for g in a.generators if g.online and g.synchronous), default=0.0)
        dem = sum(a.nominal_load_mw for a in self.areas.values() if a.energized)      # a dark area neither supplies nor demands: it must not drive the guard
        return cap, unit, dem

    def __call__(self, t: float, sim_) -> None:
        if t < self._next:
            return
        self._next = t + self.period
        cap, unit, dem = self.metrics()
        if self._cap0 is None:
            self._cap0 = cap
        lost = cap < self._cap0 - 1e-6                    # a unit (or area) is already gone: the contingency happened
        if lost and not self.resecure:
            unit = 0.0                                    # do not shed for a second, hypothetical loss while the system is running: UFLS covers that
        deficit = dem - (cap - unit - self.margin)
        if deficit > 1e-6:
            self._ok_since = None
            zone = max(self.areas, key=lambda n: self.areas[n].nominal_load_mw / max(sum(g.p_max for g in self.areas[n].generators if g.online), 1e-9))
            blocks = sorted([b for b in self.areas[zone].loads if b.connected and b.priority != Priority.CRITICAL],
                            key=lambda b: (-int(b.priority), b.p_mw))
            if self.min_overshoot:                        # least-important class that can cover the deficit, smallest blocks that do (no 112 MW for a 13 MW deficit)
                chosen = self._cover(blocks, deficit)
            else:
                chosen, got = [], 0.0
                for b in blocks:
                    if got >= deficit:
                        break
                    chosen.append(b); got += b.p_mw
            got = 0.0
            for b in chosen:
                b.connected = False; got += b.p_mw
                self.shed.append((zone, b))
                self.steps.append((round(t, 2), "SHED", f"{b.name} {b.p_mw:.0f} MW ({b.priority.name}) in {zone}; deficit was {deficit:.0f} MW"))
                self.t_first = self.t_first if self.t_first is not None else t
        elif self.shed:
            pending = sorted([(z, b) for z, b in self.shed if not b.connected], key=lambda zb: (int(zb[1].priority), zb[1].p_mw))
            if pending:
                unit_r = 0.0 if (not self.resecure and cap < (self._cap0 or cap) - 1e-6) else unit
                room = cap - unit_r - self.margin - (0.0 if (self.relaxed and lost) else 25.0) - dem
                if pending[0][1].p_mw <= room:
                    self._ok_since = self._ok_since if self._ok_since is not None else t
                    if t - self._ok_since >= self.hold:
                        used = 0.0
                        for z, b in pending:                                   # restore every block that fits, most important first, at most `batch_mw` per hold interval
                            if used + b.p_mw > room or (used > 0 and used + b.p_mw > self.batch_mw):
                                break
                            b.connected = True; used += b.p_mw
                            self.steps.append((round(t, 2), "RESTORE", f"{b.name} restored in {z}"))
                        self._ok_since = None
                else:
                    self._ok_since = None


def build(guard: bool = False, ufls: bool = True, contingency: bool = True, ass_overrides: dict | None = None):
    spec, tl, ass = load_area_spec(), load_area_timeline(), {**load_assumptions_v2(), **(ass_overrides or {})}
    unit_nom, mult = ass["unit_size_mw_nameplate"], spec.multiplier
    areas, names, kinds = {}, [], [GenKind.GAS, GenKind.HYDRO, GenKind.THERMAL]
    cap_tot = spec.derated_capacity_mw
    for a in spec.areas:
        ar = Area(a["name"])
        n_units = int(np.ceil(a["total_generation_capacity_mw"] / unit_nom - 1e-9))
        left = a["derated_max_capacity_mw"]
        for u in range(n_units):
            pm = min(unit_nom * mult, left); left -= pm
            ar.generators.append(Generator(f"{a['name']}-u{u}", kinds[u % 3], pm, inertia_h=ass["inertia_h_s"], droop_r=0.05, tg=ass["turbine_lag_s"],
                                           ramp_mw_s=ass["unit_ramp_mw_s"]))
        d0 = tl[0]["demand"][a["area_id"] - 1]
        for j, (pr, sh) in enumerate(ass["load_priority_shares"]):
            ar.loads.append(LoadBlock(f"{a['name']}-b{j}", d0 * sh, Priority[pr]))
        areas[a["name"]] = ar; names.append(a["name"])
    g0 = tl[0]["gen"]
    gen_a = np.array([ar.generators and sum(g.p_max for g in ar.generators) for ar in areas.values()], float)
    for ar, share in zip(areas.values(), gen_a / gen_a.sum()):
        tot = g0 * share
        for g in ar.generators:
            g.p_set = g.p = tot * g.p_max / sum(x.p_max for x in ar.generators)
    ms = MultiAreaSystem(areas)
    T = spec.base_mva / ass["line_x_pu"]
    ex = [areas[n].generation_mw - areas[n].demand_mw for n in names]
    t12 = ms.add_tie(names[0], names[1], T, ex[0])
    t23 = ms.add_tie(names[1], names[2], T, -ex[2])
    ms.agc = AGC().bind(ms)
    agents = [EdgeAgent(a, secondary=False, synthetic_inertia=False, ufls=ufls) for a in areas.values()]
    return spec, tl, ass, areas, names, ms, (t12, t23), agents


def run(guard: bool = False, ufls: bool = True, contingency: bool = True, duration_s: float = 12.0, dt: float = 0.02,
        gen_protection: bool = True, ass_overrides: dict | None = None, cont_override: dict | None = None) -> dict:
    spec, tl, ass, areas, names, ms, ties, agents = build(guard, ufls, contingency, ass_overrides)
    ts = [r["t"] for r in tl]
    hold = ass["hold_demand_after_s"]
    prot = GeneratorProtection() if gen_protection else None
    v07 = ass.get("guard_policy", "v08") == "v07"          # v07: whole blocks, re-secure N-1 after a loss, one block restored at a time; v08: feeders, no N-1-1, batch restore
    g = AdequacyGuard(areas, ass["n_minus_1_margin_mw"], feeders=int(ass.get("guard_feeders", 1 if v07 else 10)),
                      resecure_after_loss=bool(ass.get("guard_resecure_after_loss", v07)), min_overshoot=bool(ass.get("guard_min_overshoot", False)),
                      batch_mw=float(ass.get("guard_restore_batch_mw", 0.0 if v07 else 100.0)), relaxed_restore_after_loss=not v07) if guard else None
    base = {n: {b.name: b.p_mw / max(sum(x.p_mw for x in areas[n].loads), 1e-9) for b in areas[n].loads} for n in names}       # after the guard may have split blocks into feeders
    last = {n: areas[n].nominal_load_mw for n in names}
    rm = fit_risk_model(spec, tl)
    lim = {"L1-2": spec.lines[0]["derated_trip_limit_mw"], "L2-3": spec.lines[1]["derated_trip_limit_mw"]}
    line_t = {"L1-2": 0.0, "L2-3": 0.0}
    events: list = []
    rec = {k: [] for k in ("t", "reserve", "risk", "n1", "f1", "f2", "f3", "d1", "d2", "d3", "g1", "g2", "g3", "L12", "L23")}
    t, tripped_unit, cont = 0.0, None, {**ass["contingency"], **(cont_override or {})}
    nxt = 0.0
    unserved_mws = 0.0
    while t < duration_s - 1e-9:
        tt = min(t, hold)
        for k, n in enumerate(names):                                   # replay demand, feed-forward dispatch
            a = areas[n]
            target = float(np.interp(tt, ts, [r["demand"][k] for r in tl]))
            conn = [b for b in a.loads if b.connected]
            for b in a.loads:
                b.p_mw = target * base[n][b.name]
            d_now = a.nominal_load_mw
            delta = d_now - last[n]
            last[n] = d_now
            if delta and a.energized:
                distribute(a, delta)
        if g:
            g(t, None)
        if contingency and tripped_unit is None and t >= cont["time_s"] - 1e-9:
            a = areas[names[cont["area"] - 1]]
            sel = cont.get("unit")                                          # None = largest online unit; int = index; str = name
            if sel == "ALL":
                u = None
            elif sel is None:
                u = max((x for x in a.generators if x.online), key=lambda x: x.p)
            else:
                u = a.generators[sel] if isinstance(sel, int) else next(x for x in a.generators if x.name == sel)
            if sel == "ALL":                                                # whole-area generation loss
                lost = sum(a.trip_generator(x.name) for x in list(a.generators) if x.online)
                tripped_unit = "ALL"
                events.append((round(t, 2), "AREA_LOSS", f"all generation of {a.name} lost ({lost:.0f} MW)"))
            else:
                lost = a.trip_generator(u.name)
                tripped_unit = u.name
                events.append((round(t, 2), "UNIT_TRIP", f"{u.name} lost ({lost:.0f} MW) in {a.name}"))
        for ag in agents:
            ag.step(dt)
        ms.step(dt)
        if prot:
            for an, gn, lost, why in prot.step(t, dt, areas):
                events.append((round(t, 2), "GEN_TRIP", f"{gn} ({lost:.0f} MW): {why}"))
        for (tie, lid) in zip(ties, ("L1-2", "L2-3")):                    # line overload protection (derated trip limit, breaker delay)
            if tie.in_service and abs(tie.flow_mw) > lim[lid]:
                line_t[lid] += dt
                if line_t[lid] >= ass["breaker_trip_delay_s"]:
                    tie.in_service = False
                    events.append((round(t, 2), "LINE_TRIP", f"{lid} at {abs(tie.flow_mw):.0f} MW > {lim[lid]} MW"))
            else:
                line_t[lid] = 0.0
        unserved_mws += dt * float(sum(b.p_mw for a in areas.values() for b in a.loads if not b.connected))
        t += dt
        if t >= nxt:
            nxt += 0.1
            cap = sum(x.p_max for a in areas.values() if a.energized for x in a.generators if x.online)
            unit = max((x.p_max for a in areas.values() for x in a.generators if x.online), default=0.0)
            dem = sum(a.nominal_load_mw for a in areas.values())
            rec["t"].append(t); rec["reserve"].append(cap - dem); rec["n1"].append(cap - dem >= unit)
            rec["risk"].append(logistic_risk(dem / spec.derated_capacity_mw, rm["k"], rm["u0"]))
            for i, n in enumerate(names, 1):
                rec[f"f{i}"].append(areas[n].f); rec[f"d{i}"].append(areas[n].nominal_load_mw); rec[f"g{i}"].append(areas[n].generation_mw)
            rec["L12"].append(ties[0].flow_mw); rec["L23"].append(ties[1].flow_mw)
    out = {k: np.array(v) for k, v in rec.items()}
    ufls_mw = float(sum(x[2] for ag in agents for x in ag.ufls_log))
    out.update({"unserved_mws": unserved_mws, "events": events, "guard": g, "names": names, "ufls_shed_mw": ufls_mw, "ufls_stages": sum(len(ag.ufls_log) for ag in agents),
                "guard_shed_mw": 0.0 if g is None else float(sum(b.p_mw for _, b in g.shed)),
                "blackout": [n for n in names if not areas[n].energized], "gen_trips": list(prot.trips) if prot else [],
                "nadir_hz": float(min(out["f1"].min(), out["f2"].min(), out["f3"].min())),
                "max_line_pct": float(max(np.abs(out["L12"]).max() / lim["L1-2"], np.abs(out["L23"]).max() / lim["L2-3"]) * 100),
                "critical_shed_mw": float(sum(b.p_mw for a in areas.values() for b in a.loads if b.priority == Priority.CRITICAL and not b.connected)),
                "risk_model": rm, "areas": areas})
    return out


def sensitivity(lags=(5.0, 2.0, 1.0)) -> list[dict]:
    """The scenario depends on how fast the generating fleet can follow the data's own demand ramp (+430 MW in 2 s)."""
    rows = []
    for lag in lags:
        ov = {"turbine_lag_s": lag}
        base, none, gos = run(contingency=False, ass_overrides=ov), run(ass_overrides=ov), run(guard=True, ass_overrides=ov)
        rows.append({"turbine_lag_s": lag, "ramp_alone_ufls_mw": round(base["ufls_shed_mw"]),
                     "none_ufls_mw": round(none["ufls_shed_mw"]), "none_nadir_hz": round(none["nadir_hz"], 2),
                     "grid_os_ufls_mw": round(gos["ufls_shed_mw"]), "grid_os_guard_mw": round(gos["guard_shed_mw"]),
                     "grid_os_nadir_hz": round(gos["nadir_hz"], 2)})
    return rows
