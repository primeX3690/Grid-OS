"""Layer 4 — autonomous black-start: reboot a dead grid with no human in the loop.

Phases: ASSESS -> ENERGIZE (grid-forming battery/hydro) -> CRANK sync units ->
PICKUP loads in priority order (bounded by headroom) -> RENEWABLE reconnect
(bounded by synchronous share) -> HANDOVER (battery -> grid-following) -> COMPLETE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from gridos.l1_twin.area import Area
from .dispatch import merit_order_dispatch
from .controllers import GridFormingController, SIConfig, SecondaryControl, SyntheticInertiaController


@dataclass
class BlackStartReport:
    events: list = field(default_factory=list)
    duration_s: float = 0.0
    restored_fraction: float = 0.0
    f_min: float = 0.0
    f_max: float = 0.0
    completed: bool = False
    trace: dict = field(default_factory=lambda: {"t": [], "f": [], "load": [], "gen": [], "soc": []})


class BlackStartOrchestrator:
    def __init__(self, area: Area, dt: float = 0.1, hold_s: float = 3.0, max_time_s: float = 7200.0,
                 f_band_hz: float = 0.25, renewable_step_frac: float = 0.50, freeze_pickup_in_handover: bool = True,
                 handover_first: bool = True):
        self.a, self.dt, self.hold, self.max_t = area, dt, hold_s, max_time_s
        self.band, self.ren_frac = f_band_hz, renewable_step_frac
        self.freeze_ho = freeze_pickup_in_handover        # model checking shows that picking up load while the battery is leaving grid-forming can
                                                          # exceed the capacity left after hand-over; True (default since v0.7) closes that window; False reproduces v0.6
        self.handover_first = handover_first              # v0.8: while the battery still forms the grid, pick up only load the hand-over can still take (<= 0.85 of the
                                                          # capacity); the remainder goes in after the hand-over at the 0.92 cover (closes the capacity-band stranding)
        self.rep = BlackStartReport()

    def _ev(self, phase: str, detail: str) -> None:
        self.rep.events.append((round(self.a.t, 1), phase, detail))

    def _record(self) -> None:
        a, tr = self.a, self.rep.trace
        if int(a.t / self.dt) % 10 == 0:
            tr["t"].append(a.t); tr["f"].append(a.f); tr["load"].append(a.load_mw)
            tr["gen"].append(a.generation_mw)
            tr["soc"].append(a.batteries[0].soc if a.batteries else 0.0)

    def run(self) -> BlackStartReport:
        a, dt = self.a, self.dt
        if a.energized:
            a.blackout()
        t0 = a.t
        self._ev("ASSESS", f"blackout confirmed, {a.total_load_mw:.0f} MW load dark")
        # --- energize ---------------------------------------------------
        gfm_b = max((b for b in a.batteries if b.soc > b.soc_min + 0.1), key=lambda b: b.p_max, default=None)
        bs_units = [g for g in a.generators if g.black_start_capable]
        gfm = None
        if gfm_b is not None:
            gfm_b.grid_forming = True
            gfm = GridFormingController(gfm_b)
            a.energized, a.f = True, a.f_nom
            self._ev("ENERGIZE", f"grid-forming battery {gfm_b.name} sets voltage/frequency")
        elif bs_units:
            u = bs_units[0]
            a.energized, a.f = True, a.f_nom
            u.online, u.p, u.p_set = True, 0.0, 0.0
            self._ev("ENERGIZE", f"black-start unit {u.name} energizes island")
        else:
            self._ev("FAIL", "no black-start source available")
            return self.rep
        lfc = SecondaryControl()
        crank_at = {g.name: a.t + g.startup_time_s for g in a.generators if g.synchronous and not g.online}
        pending_loads = sorted(a.loads, key=lambda l: (int(l.priority), -l.p_mw))
        stable = 0.0
        handover = False
        si_ctrl = None
        f_lo, f_hi = a.f, a.f
        while a.t - t0 < self.max_t:
            # crank synchronous units
            for g in a.generators:
                if g.synchronous and not g.online and g.name in crank_at and a.t >= crank_at[g.name]:
                    g.online, g.p, g.p_set = True, 0.0, 0.0
                    merit_order_dispatch(a)
                    self._ev("CRANK", f"{g.name} synchronized")
            if gfm and not handover:
                gfm.step(a, dt)
            # secondary control always on once any sync unit exists
            lfc.step(a, dt)
            # load pickup (bounded by instantly-available power AND overall adequacy)
            stable = stable + dt if abs(a.f - a.f_nom) < self.band else 0.0
            sync_mw = sum(g.p_max for g in a.generators if g.online and g.synchronous)
            ren_on = sum(g.p_max * g.avail for g in a.generators if g.online and not g.synchronous)
            gfm_active = bool(gfm_b and gfm_b.grid_forming)
            if pending_loads and stable >= self.hold and not (self.freeze_ho and handover and gfm_b is not None and gfm_b.grid_forming):
                blk = pending_loads[0]
                fast = sum(min(g.p_max - g.p, g.ramp_mw_s * 10.0) for g in a.generators if g.online and g.synchronous)
                if gfm_active:      # grid-forming battery must absorb the whole step instantly
                    covered = (gfm_b.p + blk.p_mw) <= 0.8 * gfm_b.p_max
                else:               # sync units + governors + battery droop carry the step
                    bat_head = gfm_b.headroom_up if gfm_b else 0.0
                    covered = blk.p_mw <= 0.5 * fast + 0.5 * bat_head
                adequacy = sync_mw + ren_on + (0.8 * gfm_b.p_max if gfm_active else 0.0)
                ho_ok = (not self.handover_first) or handover or gfm_b is None or not gfm_active or a.nominal_load_mw + blk.p_mw <= 0.85 * (sync_mw + ren_on)
                if covered and ho_ok and a.nominal_load_mw + blk.p_mw <= 0.92 * adequacy:
                    blk.connected = True
                    pending_loads.pop(0)
                    stable = 0.0
                    merit_order_dispatch(a)
                    self._ev("PICKUP", f"{blk.name} {blk.p_mw:.0f} MW ({blk.priority.name})")
            # renewables
            gfm_mw = gfm_b.p_max if gfm_active else 0.0
            for g in a.generators:
                if not g.synchronous and not g.online:
                    if ren_on + g.p_max * g.avail <= self.ren_frac * (sync_mw + gfm_mw) / (1 - self.ren_frac) and stable >= self.hold:
                        g.online = True
                        ren_on += g.p_max * g.avail
                        merit_order_dispatch(a)
                        self._ev("RENEWABLE", f"{g.name} reconnected")
            # handover battery -> grid following when enough sync capacity
            if gfm_b and gfm_b.grid_forming and not handover and sync_mw >= 1.2 * gfm_b.p_max and a.nominal_load_mw <= 0.85 * (sync_mw + ren_on) and stable >= self.hold:
                handover = True
                self._ev("HANDOVER", "battery leaving grid-forming mode")
            if handover and gfm_b.grid_forming:
                online = [g for g in a.generators if g.online and g.synchronous]
                ramp_cap = 0.5 * sum(g.ramp_mw_s for g in online if g.p_set < g.p_max) * dt
                dp = max(-ramp_cap, min(ramp_cap, gfm_b.p * 0.02))
                gfm_b.p -= dp
                head = sum(g.p_max - g.p_set for g in online) or 1.0
                for g in online:
                    g.p_set = min(g.p_max, g.p_set + dp * (g.p_max - g.p_set) / head)
                if abs(gfm_b.p) < 0.5:
                    gfm_b.grid_forming, gfm_b.p = False, 0.0
                    si_ctrl = SyntheticInertiaController(gfm_b, SIConfig())
                    self._ev("HANDOVER", "battery now grid-following with synthetic inertia")
            if si_ctrl:
                si_ctrl.step(a, dt)
            a.step(dt)
            f_lo, f_hi = min(f_lo, a.f), max(f_hi, a.f)
            self._record()
            done = (not pending_loads and all(g.online for g in a.generators if g.synchronous or True)
                    and (si_ctrl is not None or gfm_b is None) and stable >= 10.0)
            if done:
                self.rep.completed = True
                self._ev("COMPLETE", f"all {a.total_load_mw:.0f} MW restored, f={a.f:.3f} Hz")
                break
        self.rep.duration_s = a.t - t0
        self.rep.restored_fraction = a.nominal_load_mw / a.total_load_mw if a.total_load_mw else 0.0
        self.rep.f_min, self.rep.f_max = f_lo, f_hi
        return self.rep
