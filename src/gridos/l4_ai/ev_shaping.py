"""EV charging load shaping (design note: a token per charger, throttle at the transformer limit, the owner does not notice).

Each plugged-in vehicle gets a signed CHARGE TOKEN (kW, valid for one period) from the shaper; the charger enforces it (IEC 61851 pilot / OCPP charging
profile at the hardware level). Allocation per period: (1) pause nobody whose deadline would then be missed, (2) every active charger gets its minimum
(a charger cannot run below its minimum current, 6 A single-phase = ~1.4 kW; below that it must pause), (3) the rest is shared by least laxity first (the
vehicle with the least slack to its departure gets the most), within the transformer headroom (limit minus the base load). "Without the owner noticing" holds
exactly when every vehicle still gets its required energy by its departure: ``run`` reports the energy shortfall, it is not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass

from gridos.l2_mesh.crypto import Identity, canonical, verify


@dataclass
class EV:
    name: str
    need_kwh: float
    arrive_h: float
    depart_h: float
    max_kw: float = 7.4
    min_kw: float = 1.4
    got_kwh: float = 0.0

    def laxity_h(self, t_h: float) -> float:
        remaining = self.need_kwh - self.got_kwh
        return (self.depart_h - t_h) - remaining / self.max_kw


def sign_token(ident: Identity, ev: str, kw: float, t_h: float, valid_h: float) -> dict:
    body = {"ev": ev, "kw": round(kw, 3), "from": t_h, "until": t_h + valid_h}
    return {**body, "sig": ident.sign(canonical(body)).hex()}


def check_token(public: bytes, tok: dict, t_h: float) -> float:
    """What the charger does: apply the granted power only if the token verifies and is in its validity window; otherwise fall back to 0 (pause)."""
    try:
        body = {k: tok[k] for k in ("ev", "kw", "from", "until")}
        if verify(public, bytes.fromhex(tok["sig"]), canonical(body)) and body["from"] <= t_h < body["until"]:
            return float(body["kw"])
    except (KeyError, ValueError):
        pass
    return 0.0


def allocate(evs: list[EV], t_h: float, headroom_kw: float) -> dict[str, float]:
    act = [e for e in evs if e.arrive_h <= t_h < e.depart_h and e.need_kwh - e.got_kwh > 1e-9]
    grant = {e.name: 0.0 for e in act}
    if headroom_kw <= 0 or not act:
        return grant
    act.sort(key=lambda e: e.laxity_h(t_h))                                  # most urgent first
    left = headroom_kw
    for e in act:                                                            # minimums, most urgent first, as many as fit
        m = min(e.min_kw, e.need_kwh - e.got_kwh)
        if left >= m - 1e-9:
            grant[e.name] = m; left -= m
    while left > 1e-9:                                                       # fill the most urgent first up to their maximum
        progressed = False
        for e in act:
            if grant[e.name] <= 0:
                continue
            room = min(e.max_kw, (e.need_kwh - e.got_kwh) * 1.0 / 0.25) - grant[e.name]          # a 15-min period cannot deliver more than it needs
            add = min(room, left, 1.0)
            if add > 1e-9:
                grant[e.name] += add; left -= add; progressed = True
        if not progressed:
            break
    return grant


def run(evs: list[EV], base_load_kw: list[float], limit_kw: float, period_h: float = 0.25, coordinated: bool = True, t0_h: float = 0.0) -> dict:
    import copy
    evs = copy.deepcopy(evs); peak = 0.0; n = len(base_load_kw); trace = []
    for i in range(n):
        t = t0_h + i * period_h; headroom = limit_kw - base_load_kw[i]
        if coordinated:
            g = allocate(evs, t, headroom)
        else:
            g = {e.name: (e.max_kw if (e.arrive_h <= t < e.depart_h and e.got_kwh < e.need_kwh - 1e-9) else 0.0) for e in evs}
        for e in evs:
            p = g.get(e.name, 0.0)
            e.got_kwh = min(e.need_kwh, e.got_kwh + p * period_h)
        tot = base_load_kw[i] + sum(g.values()); peak = max(peak, tot); trace.append(tot)
    short = [max(e.need_kwh - e.got_kwh, 0.0) for e in evs]
    x = [e.got_kwh / e.need_kwh for e in evs if e.need_kwh > 0]
    jain = (sum(x) ** 2) / (len(x) * sum(v * v for v in x)) if x and sum(v * v for v in x) > 0 else 1.0
    return {"peak_kw": peak, "over_limit_periods": sum(1 for v in trace if v > limit_kw + 1e-6), "unmet_kwh": sum(short), "vehicles_unmet": sum(1 for s in short if s > 0.01), "jain_fairness": jain, "trace_kw": trace}
