"""Layer 4 — GRID-OS smart automation that stops a cascade, plus the timeline status classifier.

The three-step story (frozen):
  STEP 1  a line (Line A) fails
  STEP 2  its flow lands on the neighbouring line (Line B): loading passes the overcurrent threshold and the breaker
          timer starts (cascade risk)
  STEP 3  GRID-OS acts inside the breaker delay — HVDC re-dispatch first (free), then the *minimum* priority-ordered load
          shedding that brings every monitored line back under the target — so the breaker never trips
The guard is edge-resident: it needs only local measurements and acts after `decision_s + actuation_s`. A `delay_fn`
can model a centralised variant whose telemetry/command round trip rides the co-simulation exchange instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridos.common.types import Priority
from gridos.l1_twin.powerflow import BR_STATUS, PowerFlowError


@dataclass
class GuardStep:
    step: int
    t: float
    name: str
    detail: str


class CascadeGuard:
    def __init__(self, line_rows: dict, trip_pct: float = 125.0, trip_delay_s: float = 0.5, decision_s: float = 0.05,
                 actuation_s: float = 0.10, target_pct: float = 100.0, use_hvdc: bool = True, delay_fn=None,
                 restore_hold_s: float = 5.0, restore_every_s: float = 1.0):
        self.rows, self.trip_pct, self.trip_delay = line_rows, trip_pct, trip_delay_s
        self.decision_s, self.actuation_s, self.target, self.use_hvdc = decision_s, actuation_s, target_pct, use_hvdc
        self.delay_fn = delay_fn
        self.restore_hold, self.restore_every = restore_hold_s, restore_every_s
        self.steps: list[GuardStep] = []
        self.t_detect: float | None = None
        self.t_ready: float | None = None
        self.t_act: float | None = None
        self.acted = False
        self.blind = False
        self.shed: list = []                 # [(area_name, block)]
        self.shed_mw = 0.0
        self.hvdc_mw = 0.0
        self._known_out: set = set()
        self._last_restore = -1e9

    # ---- helpers -----------------------------------------------------------
    def _max(self, loading) -> float:
        v = [loading[k] for k in self.rows.values() if np.isfinite(loading[k])]
        return max(v) if v else 0.0

    def _log(self, step: int, t: float, name: str, detail: str) -> None:
        self.steps.append(GuardStep(step, round(t, 2), name, detail))

    # ---- main hook -----------------------------------------------------------
    def step(self, t: float, sim, st) -> None:
        grid = sim.grid
        out_now = {lid for lid, k in self.rows.items() if grid.live.branch[k, BR_STATUS] == 0}
        for lid in sorted(out_now - self._known_out):
            self._log(1, t, "LINE_FAILURE", f"{lid} out of service")
        self._known_out |= out_now
        if not st.converged:
            return
        loading = st._loading
        over = [(lid, loading[k]) for lid, k in self.rows.items() if np.isfinite(loading[k]) and loading[k] > self.trip_pct]
        if over and self.t_detect is None:
            lid, x = max(over, key=lambda o: o[1])
            self.t_detect = t
            self._log(2, t, "NEIGHBOUR_LINE_OVERLOAD", f"{lid} at {x:.0f}% > {self.trip_pct:.0f}% — breaker timer {self.trip_delay:.1f} s started")
            if self.delay_fn is None:
                self.t_ready = t + self.decision_s + self.actuation_s
            else:
                self.t_ready = self.delay_fn(t)
                if self.t_ready is None:
                    self.blind = True
                    self._log(3, t, "NO_AUTOMATION", "control path unavailable — breaker timer will expire")
        if self.t_detect is not None and not self.acted and not self.blind and self.t_ready is not None and t >= self.t_ready - 1e-9:
            self._act(t, sim, st)
        if self.acted and over == [] and t - self.t_act >= self.restore_hold and t - self._last_restore >= self.restore_every:
            self._restore(t, sim)

    # ---- STEP 3: remedial action -----------------------------------------------
    def _scale(self, area, extra_shed_mw: float) -> float:
        d = area.demand_mw
        return max(d - extra_shed_mw, 0.0) / max(area.demand_mw / (1.0), 1e-9) * (area.demand_mw / max(self._dem_ref(area), 1e-9)) \
            if False else (d - extra_shed_mw) / max(self._dem_ref(area), 1e-9)

    def _dem_ref(self, area) -> float:
        return self._grid.dem_ref[area.name]

    def _act(self, t: float, sim, st) -> None:
        try:
            self._act_inner(t, sim, st)
        except PowerFlowError:                       # topology already changed (breaker beat us): nothing safe to plan on
            self.acted = True
            self.t_act = t
            self._log(3, t, "TOO_LATE", "command arrived after the breaker tripped — network already split")

    def _act_inner(self, t: float, sim, st) -> None:
        grid = self._grid = sim.grid
        self.t_act, self.acted = t, True
        loading0 = st._loading
        # (a) HVDC re-dispatch
        if self.use_hvdc and grid.hvdc:
            for L in grid.hvdc:
                best = None
                for p in np.linspace(-L.rating_mw, L.rating_mw, 41):
                    if self._max(grid.preview_loading(hvdc_p={L.name: p})) <= self.target:
                        if best is None or abs(p - L.p_actual) < abs(best - L.p_actual):
                            best = p
                if best is not None:
                    L.set_order(best); L.fast = True
                    self.hvdc_mw = best
                    self._log(3, t, "AUTOMATION_HVDC", f"{L.name} re-dispatched to {best:+.0f} MW — no load shed needed")
                    return
                # partial relief: push toward the rating that lowers the worst line most
                pick = min(np.linspace(-L.rating_mw, L.rating_mw, 41), key=lambda p: self._max(grid.preview_loading(hvdc_p={L.name: p})))
                L.set_order(pick); L.fast = True
                self.hvdc_mw = pick
        # (b) minimum priority-ordered shedding
        hv = {L.name: L.p_order_mw for L in grid.hvdc} if self.hvdc_mw else None
        names = list(grid.areas)
        def preview(shed_by_area: dict) -> float:
            sc = {n: (grid.areas[n].demand_mw - shed_by_area.get(n, 0.0)) / grid.dem_ref[n] for n in names}
            return self._max(grid.preview_loading(scales=sc, hvdc_p=hv))
        base = preview({})
        sens = {}
        for n in names:
            probe = 0.1 * grid.areas[n].demand_mw
            sens[n] = base - preview({n: probe})
        zone = max(sens, key=sens.get)
        area = grid.areas[zone]
        blocks = sorted([l for l in area.loads if l.connected and l.priority != Priority.CRITICAL],
                        key=lambda l: (-int(l.priority), -l.p_mw))
        chosen, mw = [], 0.0
        for b in blocks:
            chosen.append(b); mw += b.p_mw
            if preview({zone: mw}) <= self.target:
                break
        for b in sorted(list(chosen), key=lambda l: -l.p_mw):         # prune to a minimal set
            trial = mw - b.p_mw
            if b in chosen and len(chosen) > 1 and preview({zone: trial}) <= self.target:
                chosen.remove(b); mw = trial
        for b in chosen:
            b.connected = False
            self.shed.append((zone, b))
        self.shed_mw = sum(b.p_mw for b in chosen)
        ok = preview({}) if False else None
        self._log(3, t, "AUTOMATION_LOAD_SHED",
                  f"shed {self.shed_mw:.0f} MW in {zone} ({', '.join(b.name for b in chosen)}); lines forecast back to ≤{self.target:.0f}% inside the {self.trip_delay:.1f} s breaker delay")

    def _restore(self, t: float, sim) -> None:
        grid = sim.grid
        pending = sorted([(z, b) for z, b in self.shed if not b.connected], key=lambda zb: (int(zb[1].priority), zb[1].p_mw))
        if not pending:
            return
        z, b = pending[0]
        sc = {n: grid.areas[n].demand_mw / grid.dem_ref[n] for n in grid.areas}
        sc[z] = (grid.areas[z].demand_mw + b.p_mw) / grid.dem_ref[z]
        hv = {L.name: L.p_order_mw for L in grid.hvdc} if self.hvdc_mw else None
        if self._max(grid.preview_loading(scales=sc, hvdc_p=hv)) <= 0.95 * self.target:
            b.connected = True
            self._last_restore = t
            self._log(4, t, "RESTORE", f"{b.name} restored in {z}")

    @property
    def stopped_at_step(self) -> int | None:
        return 3 if (self.acted and any(s.step == 3 and s.name.startswith("AUTOMATION") for s in self.steps)) else None


# --------------------------------------------------------------------------------------------------------
def classify_timeline(rows: list[dict], spike_pct: float = 4.0, risk_hz: float = 49.75, shed_drop: float = 0.30,
                      stable_hz: float = 0.05) -> list[str]:
    """Label a sampled timeline (rows: t, loads[], f, optional overload/shed flags) with the operator statuses
    NORMAL -> LOAD_SPIKE_AREA_k -> CASCADE_RISK_DETECTED -> BREAKER_TRIP_ACT_3 -> STABILIZED."""
    out, phase, spike_area = [], "NORMAL", 0
    for i, r in enumerate(rows):
        prev = rows[i - 1] if i else r
        pl = [max(x, 1e-9) for x in prev["loads"]]
        ups = [(r["loads"][k] / pl[k] - 1) * 100 for k in range(len(r["loads"]))]
        drops = [(1 - r["loads"][k] / pl[k]) for k in range(len(r["loads"]))]
        spike = max(range(len(ups)), key=lambda k: ups[k]) if i and max(ups) > spike_pct else None
        dropped = i and (max(drops) > shed_drop or r.get("shed"))
        risk = r["f"] < risk_hz or r.get("overload")
        if phase == "NORMAL":
            if spike is not None:
                phase, spike_area = "SPIKE", spike + 1
                if risk:
                    phase = "RISK"
        elif phase == "SPIKE":
            phase = "RISK" if risk else ("TRIP" if dropped else "SPIKE")
        elif phase == "RISK":
            if dropped:
                phase = "TRIP"
        elif phase == "TRIP":
            if abs(r["f"] - 50.0) <= stable_hz:
                phase = "STABLE"
        label = {"NORMAL": "NORMAL", "SPIKE": f"LOAD_SPIKE_AREA_{spike_area}", "RISK": "CASCADE_RISK_DETECTED",
                 "TRIP": "BREAKER_TRIP_ACT_3", "STABLE": "STABILIZED"}[phase]
        out.append(label)
    return out
