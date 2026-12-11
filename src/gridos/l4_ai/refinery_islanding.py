"""Layer 4 - captive power plant (refinery / process-industry) islanding and fast load shedding.

Situation: a refinery runs its captive generators in parallel with the utility and IMPORTS ``p_import_mw`` through a tie. When the tie opens (utility fault, loss of mains)
the plant is an island with a generation deficit equal to the import. Frequency falls at RoCoF = deficit / (2 H S) until governors pick up; if it falls below the turbine
under-frequency limit the generators trip and the whole site is dark.

Three schemes are simulated on the same single-machine-equivalent swing model (per unit on the island's generator rating, first-order governor with droop and headroom limit, load damping):

``none``   no shedding (only governor response)
``ufls``   conventional frequency stages (threshold, delay, MW per stage) plus breaker time
``fast``   FAST LOAD SHEDDING: triggered by the tie-breaker open signal, not by frequency. The amount is PRE-COMPUTED from the import and from how much the governors can
           deliver in time (``shed_mw``), loads are taken in ascending priority, relay + breaker latency is modelled; a UFLS backup stays armed.

What is claimed: the numbers come from this reduced model with the inputs given; they are not a substitute for a dynamic study of the site (machine models, steam/gas
turbine dynamics, voltage, motor re-acceleration). Priority 0 loads (critical process) are never shed by any scheme; if the deficit cannot be covered without them the result
says so (``critical_shed_needed``) instead of shedding them.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

from dataclasses import dataclass

import numpy as np


@dataclass
class Gen:
    name: str
    p_mw: float            # pre-event output
    p_max_mw: float
    h_s: float = 4.0       # inertia constant on own rating
    droop: float = 0.04    # pu on own rating
    tau_g_s: float = 0.4   # governor/turbine first-order lag (gas turbine: fast but load-pick-up limited)
    s_mva: float | None = None


@dataclass
class Load:
    name: str
    mw: float
    priority: int          # 0 = critical (never shed), higher number = shed first


@dataclass
class Island:
    gens: list[Gen]
    loads: list[Load]
    p_import_mw: float
    f_nom: float = _dc_field(default_factory=nominal_frequency)
    load_damping: float = 1.0       # pu load change per pu frequency change
    trip_hz: float = 47.5           # turbine under-frequency trip (set from the OEM curve)
    trip_hold_s: float = 0.0        # time below trip_hz before trip (0 = instantaneous, conservative)

    def check(self) -> None:
        pg = sum(g.p_mw for g in self.gens); pl = sum(l.mw for l in self.loads)
        if abs(pg + self.p_import_mw - pl) > 1e-6 * max(pl, 1.0):
            raise ValueError(f"power balance before the event: gen {pg} + import {self.p_import_mw} != load {pl}")
        if self.p_import_mw < 0:
            raise ValueError("p_import_mw must be >= 0 (export islanding is a different problem: over-frequency)")

    @property
    def s_base(self) -> float:
        return sum(g.s_mva or g.p_max_mw for g in self.gens)

    @property
    def h_eq(self) -> float:
        return sum(g.h_s * (g.s_mva or g.p_max_mw) for g in self.gens) / self.s_base

    @property
    def headroom_mw(self) -> float:
        return sum(g.p_max_mw - g.p_mw for g in self.gens)


@dataclass
class Stage:
    f_hz: float
    delay_s: float
    mw: float


DEFAULT_UFLS = (Stage(49.0, 0.20, 0.0), Stage(48.8, 0.20, 0.0), Stage(48.6, 0.20, 0.0))   # mw filled by ``ufls_stages``


def shed_order(loads: list[Load]) -> list[Load]:
    return sorted([l for l in loads if l.priority > 0], key=lambda l: (-l.priority, -l.mw))


def pick(loads: list[Load], need_mw: float) -> tuple[list[Load], float]:
    """Take loads in shed order until ``need_mw`` is covered; stops at critical. Returns (chosen, MW shed)."""
    out, tot = [], 0.0
    for l in shed_order(loads):
        if tot >= need_mw - 1e-9:
            break
        out.append(l); tot += l.mw
    return out, tot


def fast_shed_amount(isl: Island, ride_s: float = 1.0, margin: float = 1.1) -> float:
    """Pre-computed fast-shed MW: the part of the import the governors cannot deliver within ``ride_s``, with a margin.
    Governor pick-up within ride_s is headroom limited and first-order: sum_i min(headroom_i, share_i * (1 - exp(-ride/tau_i))) with the deficit shared by droop."""
    deficit = isl.p_import_mw
    droop_w = np.array([(g.s_mva or g.p_max_mw) / g.droop for g in isl.gens]); share = droop_w / droop_w.sum()
    pick_up = sum(min(g.p_max_mw - g.p_mw, deficit * s * (1 - np.exp(-ride_s / g.tau_g_s))) for g, s in zip(isl.gens, share))
    return max(0.0, margin * (deficit - pick_up))


def ufls_stages(isl: Island, fractions=(0.4, 0.3, 0.3)) -> list[Stage]:
    deficit = max(0.0, isl.p_import_mw - isl.headroom_mw)
    need = max(deficit, 0.15 * isl.p_import_mw)
    return [Stage(s.f_hz, s.delay_s, need * fr) for s, fr in zip(DEFAULT_UFLS, fractions)]


def simulate(isl: Island, scheme: str = "fast", t_end: float = 20.0, dt: float = 0.001, breaker_s: float = 0.080, relay_s: float = 0.020,
             stages: list[Stage] | None = None, fast_mw: float | None = None, tie_open_t: float = 0.1) -> dict:
    isl.check()
    if scheme not in ("none", "ufls", "fast"):
        raise ValueError(scheme)
    sb = isl.s_base; f0 = isl.f_nom
    stages = (stages if stages is not None else ufls_stages(isl)) if scheme != "none" else []
    gens = isl.gens
    p = np.array([g.p_mw for g in gens]) / sb                        # pu on island base
    pmax = np.array([g.p_max_mw for g in gens]) / sb
    droop_pu = np.array([g.droop * sb / (g.s_mva or g.p_max_mw) for g in gens])   # droop converted to island base
    tau = np.array([g.tau_g_s for g in gens])
    pset = p.copy()
    pl0 = sum(l.mw for l in isl.loads) / sb
    shed_pu = 0.0
    imp = isl.p_import_mw / sb
    H = isl.h_eq
    df = 0.0                                                           # pu frequency deviation
    events: list[tuple[float, str, float]] = []
    pending: list[tuple[float, float, str]] = []                       # (time to act, MW, label)
    armed = [True] * len(stages); below_since = [None] * len(stages)
    fast_chosen: list[Load] = []; fast_done = False
    shed_loads: list[Load] = []
    critical_needed = False
    n = int(t_end / dt); tr = np.empty((n, 2)); nadir = 0.0; t_below_trip = 0.0; tripped_at = None
    island = False
    for k in range(n):
        t = k * dt
        if not island and t >= tie_open_t:
            island = True; events.append((t, "TIE_OPEN", isl.p_import_mw))
            if scheme == "fast" and not fast_done:
                need = fast_shed_amount(isl) if fast_mw is None else fast_mw
                fast_chosen, got = pick(isl.loads, need); fast_done = True
                critical_needed = got < need - 1e-9 and need > 0
                if fast_chosen:
                    pending.append((t + relay_s + breaker_s, got, "FAST_SHED"))
                    shed_loads += fast_chosen
        for i, s in enumerate(stages):                                  # frequency stages: backup in 'fast', primary in 'ufls'
            f = f0 * (1 + df)
            if armed[i] and island and f < s.f_hz:
                below_since[i] = t if below_since[i] is None else below_since[i]
                if t - below_since[i] >= s.delay_s:
                    chosen, got = pick([l for l in isl.loads if l not in shed_loads], s.mw)
                    armed[i] = False
                    if chosen:
                        shed_loads += chosen; pending.append((t + relay_s + breaker_s, got, f"UFLS{i+1}"))
                    elif s.mw > 0:
                        critical_needed = True
            elif armed[i]:
                below_since[i] = None
        for j in range(len(pending) - 1, -1, -1):
            if t >= pending[j][0]:
                shed_pu += pending[j][1] / sb; events.append((t, pending[j][2], pending[j][1])); pending.pop(j)
        pl = (pl0 - shed_pu) * (1 + isl.load_damping * df)
        imp_now = 0.0 if island else imp
        # governor: target = pset - df/R (pu on island base), clipped to [0, pmax]; first-order lag
        tgt = np.clip(pset - df / droop_pu, 0.0, pmax)
        p += (tgt - p) * dt / tau
        pm = float(p.sum())
        ddf = (pm + imp_now - pl) / (2 * H)
        df += ddf * dt
        f = f0 * (1 + df); nadir = min(nadir, df)
        tr[k] = (t, f)
        if f < isl.trip_hz:
            t_below_trip += dt
            if t_below_trip > isl.trip_hold_s and tripped_at is None:
                tripped_at = t; events.append((t, "GEN_UNDERFREQ_TRIP", 0.0)); break
        else:
            t_below_trip = 0.0
    tr = tr[: k + 1]
    f = tr[:, 1]
    f_min = float(f.min()); i_min = int(f.argmin())
    rocof = float(np.min(np.diff(f) / dt)) if len(f) > 3 else 0.0
    rec = np.where((tr[:, 0] > tr[i_min, 0]) & (f >= f0 - 0.5))[0]
    kept_mw = sum(l.mw for l in isl.loads) - sum(l.mw for l in shed_loads)
    return {"scheme": scheme, "blackout": tripped_at is not None, "trip_time_s": tripped_at, "nadir_hz": f_min, "nadir_time_s": float(tr[i_min, 0]),
            "max_rocof_hz_s": rocof, "final_hz": float(f[-1]), "recovered_to_49_5_s": float(tr[rec[0], 0]) if len(rec) else None,
            "shed_mw": sum(l.mw for l in shed_loads), "shed_loads": [l.name for l in shed_loads], "critical_shed_needed": bool(critical_needed),
            "load_kept_mw": kept_mw, "events": events, "trace": tr}


def compare(isl: Island, **kw) -> dict:
    out = {}
    for sch in ("none", "ufls", "fast"):
        r = simulate(isl, sch, **kw); out[sch] = {k: v for k, v in r.items() if k != "trace"}
    return out


def example_refinery() -> Island:
    """Illustrative 220 MW site: 3 gas turbines + 1 steam turbine, 80 MW imported, only 45 MW of spinning headroom. Generic numbers (not any named site)."""
    gens = [Gen("GT1", 40, 50, 4.5, 0.04, 0.5), Gen("GT2", 40, 50, 4.5, 0.04, 0.5), Gen("GT3", 35, 50, 4.5, 0.04, 0.5), Gen("ST1", 25, 35, 3.5, 0.05, 1.5)]
    loads = [Load("crude_unit_drives", 55, 0), Load("FCC_compressors", 45, 0), Load("utilities_cooling", 30, 1), Load("hydrotreater", 28, 1), Load("tank_farm_pumps", 18, 2),
             Load("offsites", 15, 3), Load("admin_workshops", 10, 4), Load("flare_gas_recovery", 9, 2), Load("wastewater", 10, 2)]
    return Island(gens, loads, p_import_mw=sum(l.mw for l in loads) - sum(g.p_mw for g in gens))
