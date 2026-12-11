"""Layer 4 - DERMS / virtual power plant: aggregate many small batteries, EVs and curtailable inverters into one dispatchable resource.

Each asset reports a state; the aggregator computes the feasible envelope for the next interval, accepts a request (MW up = inject / reduce load, MW down = absorb), allocates it, and
updates states with the energy actually moved. What it guarantees (tests):
* no asset leaves its power limits or SoC bounds; the delivered MW is what the assets can do, a shortfall is reported, never hidden
* an EV is never allowed to drop below the charging rate that still reaches its departure energy (V2G only if the owner enabled it and energy above that floor exists)
* assets that have not reported for longer than ``timeout_s`` are excluded from the envelope (a stale asset cannot be counted on)
* an asset whose envelope excludes zero (an EV that must charge now) is set to its forced value first and the request is allocated on top of it, so a request for injection
  cannot starve a departure
* allocation is by remaining capacity (pro-rata) or by marginal cost (merit order); the sum equals the delivered total
Sign convention: p > 0 = injection into the grid (discharge / generation / load reduction), p < 0 = absorption (charging).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Asset:
    name: str
    kind: str                       # "bess", "ev", "pv", "load"
    p_inj_max: float                # kW max injection
    p_abs_max: float                # kW max absorption (positive number)
    e_cap_kwh: float = 0.0
    soc_kwh: float = 0.0
    soc_min_kwh: float = 0.0
    eta: float = 0.95               # one-way
    last_seen_s: float = 0.0
    cost: float = 0.0               # marginal cost for merit-order dispatch
    # EV
    plugged: bool = True
    v2g_ok: bool = False
    depart_in_h: float = 8.0
    need_kwh: float = 0.0           # energy still needed (above current SoC) at departure
    # PV
    p_avail_kw: float = 0.0         # currently available PV (injection can be curtailed from it, not increased beyond)
    p_now_kw: float = 0.0           # present output / baseline (kW, + injection)


def envelope(a: Asset, dt_h: float, now_s: float, timeout_s: float = 60.0) -> tuple[float, float]:
    """(p_min, p_max) feasible for the next interval; p_min <= 0 <= p_max for storage."""
    if now_s - a.last_seen_s > timeout_s:
        return (0.0, 0.0)
    if a.kind == "bess":
        p_max = min(a.p_inj_max, (a.soc_kwh - a.soc_min_kwh) * a.eta / dt_h)
        p_min = -min(a.p_abs_max, (a.e_cap_kwh - a.soc_kwh) / (a.eta * dt_h))
        return (min(p_min, 0.0), max(p_max, 0.0))
    if a.kind == "ev":
        if not a.plugged:
            return (0.0, 0.0)
        eta = a.eta; T = a.depart_in_h
        # latest-start rule: after this interval the remaining energy must still be deliverable at full power before departure
        if a.need_kwh <= 0:
            min_charge = 0.0
        elif T > dt_h:
            min_charge = max(0.0, (a.need_kwh - a.p_abs_max * eta * (T - dt_h)) / (eta * dt_h))
        else:
            min_charge = a.need_kwh / (eta * dt_h)
        min_charge = min(min_charge, a.p_abs_max)
        max_charge = min(a.p_abs_max, (a.e_cap_kwh - a.soc_kwh) / (eta * dt_h))
        p_lo = -max(max_charge, min_charge)
        p_hi = -min_charge
        if a.v2g_ok and T > dt_h:
            by_soc = (a.soc_kwh - a.soc_min_kwh) * eta / dt_h
            by_departure = (a.p_abs_max * eta * (T - dt_h) - a.need_kwh) * eta / dt_h     # discharging adds to the energy still needed
            v2g = min(a.p_inj_max, by_soc, by_departure)
            if v2g > 0:                                                    # a negative bound would only restate (and loosen) the forced charge
                p_hi = max(p_hi, v2g)
        return (p_lo, p_hi)
    if a.kind == "pv":
        # only curtailment (reducing injection) is available as a down-regulation: p range is [-(p_now) .. 0] relative to baseline; positive side none
        return (-max(a.p_now_kw, 0.0), 0.0)
    if a.kind == "load":
        return (0.0, min(a.p_inj_max, a.p_now_kw))                           # load reduction counts as injection, bounded by the present load
    raise ValueError(a.kind)


def aggregate(assets: list[Asset], dt_h: float, now_s: float, timeout_s: float = 60.0) -> dict:
    lo = hi = 0.0; n_ok = 0
    for a in assets:
        l, h = envelope(a, dt_h, now_s, timeout_s); lo += l; hi += h; n_ok += (l != 0 or h != 0)
    return {"p_min_kw": lo, "p_max_kw": hi, "assets_in_envelope": n_ok, "assets_total": len(assets)}


def dispatch(assets: list[Asset], request_kw: float, dt_h: float, now_s: float, mode: str = "prorata", timeout_s: float = 60.0) -> dict:
    """Allocate ``request_kw`` (+ inject, - absorb) and update states. Returns delivered, shortfall and the per-asset setpoints."""
    env = {a.name: envelope(a, dt_h, now_s, timeout_s) for a in assets}
    cost = {a.name: a.cost for a in assets}
    # baseline: an asset whose envelope excludes 0 MUST move (an EV that has to charge now to make its departure); the request is allocated on top of those forced setpoints
    sp = {n: min(max(0.0, lo), hi) for n, (lo, hi) in env.items()}
    residual = request_kw - sum(sp.values())
    if residual >= 0:
        cap = {n: hi - sp[n] for n, (lo, hi) in env.items() if hi - sp[n] > 1e-12}
        left = residual
        if mode == "merit":
            for n in sorted(cap, key=lambda n: cost[n]):
                x = min(cap[n], left); sp[n] += x; left -= x
        else:
            tot = sum(cap.values()); f = min(1.0, residual / tot) if tot > 0 else 0.0
            for n in cap:
                sp[n] += cap[n] * f
    else:
        cap = {n: sp[n] - lo for n, (lo, hi) in env.items() if sp[n] - lo > 1e-12}
        left = -residual
        if mode == "merit":
            for n in sorted(cap, key=lambda n: -cost[n]):
                x = min(cap[n], left); sp[n] -= x; left -= x
        else:
            tot = sum(cap.values()); f = min(1.0, -residual / tot) if tot > 0 else 0.0
            for n in cap:
                sp[n] -= cap[n] * f
    for a in assets:
        p = sp[a.name]
        if a.kind in ("bess", "ev"):
            a.soc_kwh += (-p * a.eta * dt_h) if p < 0 else (-p * dt_h / a.eta)
            if a.kind == "ev":
                a.need_kwh = max(0.0, a.need_kwh + (p * dt_h / a.eta if p > 0 else p * a.eta * dt_h))
                a.depart_in_h = max(0.0, a.depart_in_h - dt_h)
            assert a.soc_min_kwh - 1e-9 <= a.soc_kwh <= a.e_cap_kwh + 1e-9, (a.name, a.soc_kwh)
        if a.kind == "pv":
            a.p_now_kw = max(0.0, a.p_now_kw + p)
        if a.kind == "load":
            a.p_now_kw = max(0.0, a.p_now_kw - p)
    delivered = sum(sp.values())
    return {"requested_kw": request_kw, "delivered_kw": delivered, "shortfall_kw": request_kw - delivered, "setpoints_kw": sp}


# ---------------------------------------------------------------- US pack: FERC Order 2222 aggregation + OpenADR 3.0 events
import json as _json
from dataclasses import dataclass as _dc, field as _field

FERC2222_MIN_AGGREGATION_KW = 100.0           # Order 2222: RTO/ISO may not set the minimum aggregation size above 100 kW


@_dc
class AggregationRegistration:
    """A DER aggregator's registration with an RTO/ISO. ``nodes`` maps asset name -> pricing node/zone (aggregations are limited to one node or
    zone, as defined by the ISO's market rules); ``utility`` maps asset -> distribution utility for the coordination/review process."""
    aggregator: str
    iso: str
    assets: list
    nodes: dict
    utility: dict = _field(default_factory=dict)
    service: str = "energy"
    allow_multi_node: bool = False


def validate_registration(reg: AggregationRegistration, existing: list | None = None) -> dict:
    """Checks that can be automated; the utility review, telemetry and metering requirements stay with the ISO tariff. Returns {ok, issues}."""
    issues = []
    cap = sum(max(a.p_inj_max, a.p_abs_max) for a in reg.assets)
    if cap < FERC2222_MIN_AGGREGATION_KW:
        issues.append(f"aggregate capacity {cap:.0f} kW is below the {FERC2222_MIN_AGGREGATION_KW:.0f} kW minimum")
    missing = [a.name for a in reg.assets if a.name not in reg.nodes]
    if missing:
        issues.append(f"no pricing node for: {', '.join(missing)}")
    if len({reg.nodes[a.name] for a in reg.assets if a.name in reg.nodes}) > 1 and not reg.allow_multi_node:
        issues.append("assets span several pricing nodes/zones; this ISO requires a single node or zone")
    if len({a.name for a in reg.assets}) != len(reg.assets):
        issues.append("duplicate asset in registration")
    if reg.service != "energy" and not reg.service:
        issues.append("service not specified")
    taken = {(r.service, a.name): r.aggregator for r in (existing or []) for a in r.assets}
    for a in reg.assets:
        other = taken.get((reg.service, a.name))
        if other and other != reg.aggregator:
            issues.append(f"{a.name} is already registered by {other} for {reg.service} (double counting)")
    no_util = [a.name for a in reg.assets if a.name not in reg.utility]
    if no_util:
        issues.append(f"distribution utility unknown for: {', '.join(no_util)} (needed for the coordination review)")
    return {"ok": not issues, "issues": issues, "capacity_kw": cap}


def wholesale_bid(assets: list, dt_h: float, now_s: float, price_steps: tuple = (20.0, 50.0, 120.0)) -> list:
    """Offer curve [(price, cumulative_kw)] from the aggregate flexible envelope: assets are offered in merit order of their marginal cost."""
    items = sorted(((a.cost, envelope(a, dt_h, now_s)[1]) for a in assets), key=lambda x: x[0])
    out, cum = [], 0.0
    for c, up in items:
        cum += max(up, 0.0)
        out.append((float(c), float(cum)))
    return out


OPENADR3_PAYLOADS = {"SIMPLE", "PRICE", "LOAD_DISPATCH", "LOAD_CONTROL", "DISPATCH_SETPOINT", "CHARGE_STATE_SETPOINT", "EXPORT_PRICE", "IMPORT_PRICE"}


def validate_openadr3_event(ev: dict) -> list:
    """Structural validation of an OpenADR 3.0 `event` object (VTN -> VEN): programID, intervalPeriod and >=1 interval with typed payloads."""
    e = []
    if not isinstance(ev, dict):
        return ["event is not an object"]
    for k in ("programID", "intervals"):
        if k not in ev:
            e.append(f"missing {k}")
    ivs = ev.get("intervals", [])
    if not isinstance(ivs, list) or not ivs:
        e.append("intervals must be a non-empty list")
        return e
    for i, iv in enumerate(ivs):
        pl = iv.get("payloads") if isinstance(iv, dict) else None
        if not pl:
            e.append(f"interval {i} has no payloads")
            continue
        for p in pl:
            if p.get("type") not in OPENADR3_PAYLOADS:
                e.append(f"interval {i}: unsupported payload type {p.get('type')!r}")
            vals = p.get("values")
            if not isinstance(vals, list) or not vals or not all(isinstance(v, (int, float)) and v == v for v in vals):
                e.append(f"interval {i}: payload values must be finite numbers")
    return e


def openadr3_to_dispatch(ev: dict, assets: list, dt_h: float, now_s: float) -> dict:
    """Map the first LOAD_DISPATCH / DISPATCH_SETPOINT payload (kW, + = inject, VEN convention here) to a dispatch of the aggregate; invalid events are refused."""
    errs = validate_openadr3_event(ev)
    if errs:
        return {"accepted": False, "errors": errs}
    kw = next((p["values"][0] for iv in ev["intervals"] for p in iv["payloads"] if p["type"] in ("LOAD_DISPATCH", "DISPATCH_SETPOINT")), None)
    if kw is None:
        return {"accepted": True, "dispatch": None, "note": "no dispatch payload (informational event)"}
    return {"accepted": True, "dispatch": dispatch(assets, float(kw), dt_h, now_s), "requested_kw": float(kw)}


def openadr3_report(program_id: str, event_id: str, delivered_kw: float, ts_iso: str) -> dict:
    return {"programID": program_id, "eventID": event_id, "resources": [{"resourceName": "aggregate", "intervals": [{"id": 0, "payloads": [{"type": "USAGE", "values": [float(delivered_kw)]}]}]}], "createdDateTime": ts_iso}
