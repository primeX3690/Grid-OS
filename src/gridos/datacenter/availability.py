"""Data-centre availability arithmetic and voltage ride-through (design note: "99.999 % uptime, zero voltage fluctuation, Grid-OS Data Center Shield").

Two separate questions, two separate answers:
* Availability (minutes of lost load per year) is decided by the redundancy of the power chain: utility feed(s), UPS modules, static transfer switch, generators, and the common-cause
  failures that defeat independence. ``availability`` evaluates N, N+1 and 2N topologies. Software coordinates; it does not add a path. Five nines is 5.26 min/year.
* "Zero voltage fluctuation, microseconds" is a HARDWARE property: a double-conversion UPS (or battery on a DC bus) has no transfer time; a line-interactive unit transfers in
  ms; a static transfer switch in ~4 ms. Software cannot act inside that time, it can keep batteries charged, start generators, and schedule maintenance. ``itic_ok`` checks a
  sag against the ITIC/CBEMA-style tolerance envelope (simplified piecewise form).
All reliability inputs are TYPICAL planning values (arguments), not data from any site.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

HOURS = 8760.0


@dataclass
class Params:
    grid_outages_per_year: float = 4.0
    grid_outage_mean_h: float = 1.5                # exponential duration
    battery_autonomy_min: float = 10.0
    gen_start_ok: float = 0.98                     # probability one generator starts and takes load
    gen_run_ok: float = 0.995                      # probability it keeps running through the outage
    ups_mtbf_h: float = 250_000.0; ups_mttr_h: float = 8.0
    sts_mtbf_h: float = 500_000.0; sts_mttr_h: float = 4.0
    dist_mtbf_h: float = 1_000_000.0; dist_mttr_h: float = 6.0        # PDU / busway / breakers
    beta: float = 0.05                             # common-cause fraction between the two paths of a 2N design (shared maintenance error, fire, flood, controls)


def _u(mtbf: float, mttr: float) -> float:
    return mttr / (mtbf + mttr)


def _grid_event_downtime_h(p: Params, p_gen_fail: float) -> float:
    """Expected load-off hours per year from utility outages: after the battery autonomy the load survives only if a generator takes over."""
    tau = p.battery_autonomy_min / 60.0; mean = p.grid_outage_mean_h
    beyond = mean * math.exp(-tau / mean)                             # E[(D - tau)+] for exponential D
    return p.grid_outages_per_year * p_gen_fail * beyond


def availability(topology: str, p: Params | None = None) -> dict:
    p = p or Params()
    ups_u, sts_u, dist_u = _u(p.ups_mtbf_h, p.ups_mttr_h), _u(p.sts_mtbf_h, p.sts_mttr_h), _u(p.dist_mtbf_h, p.dist_mttr_h)
    gen_ok = p.gen_start_ok * p.gen_run_ok
    if topology == "N":                         # one utility, one generator, one UPS, one path
        hw_u = ups_u + sts_u + dist_u
        down_grid = _grid_event_downtime_h(p, 1.0 - gen_ok)
    elif topology == "N+1":                     # redundant UPS modules and generators, single distribution path
        hw_u = ups_u ** 2 * 3.0 + sts_u + dist_u          # a 2-of-3 UPS group fails only when two modules are down (approximated by 3 u^2)
        down_grid = _grid_event_downtime_h(p, (1.0 - gen_ok) ** 2)
    elif topology == "2N":                      # two independent paths, each with its own UPS, generator and distribution; common-cause term
        path_u = ups_u + sts_u + dist_u
        hw_u = path_u ** 2 + p.beta * path_u
        down_grid = _grid_event_downtime_h(p, (1.0 - gen_ok) ** 2) + p.beta * _grid_event_downtime_h(p, 1.0 - gen_ok)
    else:
        raise ValueError(topology)
    down_h = hw_u * HOURS + down_grid
    a = 1.0 - down_h / HOURS
    return {"topology": topology, "availability": a, "downtime_min_per_year": down_h * 60.0, "nines": -math.log10(1.0 - a) if a < 1.0 else float("inf"), "five_nines_budget_min": 5.26}


def sensitivity_beta(betas=(0.0, 0.02, 0.05, 0.1, 0.2)) -> dict:
    return {b: availability("2N", Params(beta=b))["downtime_min_per_year"] for b in betas}


# ----------------------------------------------------------------------------- ride-through
TRANSFER_TIME_S = {"double_conversion_ups": 0.0, "line_interactive_ups": 0.008, "static_transfer_switch": 0.004, "generator_start_and_load": 12.0, "mechanical_ats": 0.1}


def itic_ok(depth_pu: float, duration_s: float) -> bool:
    """Simplified ITIC/CBEMA tolerance for sags (depth_pu = remaining voltage): what a typical IT power supply rides through WITHOUT a UPS."""
    if duration_s <= 0.02:
        return depth_pu >= 0.0 if duration_s <= 0.0083 else depth_pu >= 0.7          # up to ~half a cycle even an interruption; to one cycle 70 %
    if duration_s <= 0.5:
        return depth_pu >= 0.7
    if duration_s <= 10.0:
        return depth_pu >= 0.8
    return depth_pu >= 0.9


def ride_through(depth_pu: float, duration_s: float, source: str) -> dict:
    """Does the load see the sag? ``source`` is the equipment between the grid and the servers."""
    t = TRANSFER_TIME_S[source]
    seen = (not itic_ok(depth_pu, min(t, duration_s))) if t > 0 else False
    return {"source": source, "transfer_time_s": t, "load_sees_disturbance_s": min(t, duration_s) if seen else 0.0, "ok": not seen}


def voltage_dips(samples_pu: list[float], sample_spacing_ms: float, threshold_pu: float = 0.9) -> list[dict]:
    """Identify dips from timestamp-aligned RMS samples recorded by a field monitor."""
    import math
    if (len(samples_pu) < 2 or not math.isfinite(sample_spacing_ms) or sample_spacing_ms <= 0
            or not 0 < threshold_pu <= 1 or any(not math.isfinite(v) or not 0 <= v <= 2 for v in samples_pu)):
        raise ValueError("provide a valid voltage trace, sample spacing and dip threshold")
    events = []
    start = None
    minimum = float("inf")
    for i, value in enumerate([*samples_pu, threshold_pu]):
        if value < threshold_pu:
            start = i if start is None else start
            minimum = min(minimum, value)
        elif start is not None:
            duration = (i - start) * sample_spacing_ms
            complete = start > 0 and i < len(samples_pu)
            events.append({"start_offset_ms": start * sample_spacing_ms, "duration_ms": duration,
                           "minimum_voltage_pu": minimum, "complete": complete,
                           "resolved_below_10ms": complete and duration + sample_spacing_ms < 10})
            start, minimum = None, float("inf")
    return events
