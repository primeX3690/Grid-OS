"""Thermal-limit-aware routing: set each tie's usable capacity from its conductor's dynamic rating, then route (design note: Layer 3).

``thermal_caps`` converts weather (ambient, wind, sun) into the MW that a line may carry NOW (IEEE 738 steady state from ``l1_twin.dlr``, per circuit, at the
line's voltage and a power factor) and clamps the router's capacity to min(nameplate, thermal). The router already prefers uncongested paths, so a hot afternoon
moves traffic to the cooler alternative without any new routing code. Congestion handling (throttle/reroute) is ``interlayer.l3_l4`` and ``l3_packets.injection``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from gridos.l1_twin.dlr import Conductor, ampacity
from gridos.l3_packets.router import EnergyRouter


@dataclass
class LineSpec:
    a: str
    b: str
    conductor: Conductor
    kv: float
    circuits: int = 1
    bundle: int = 1
    pf: float = 0.95


def thermal_mw(spec: LineSpec, ambient_c: float, wind_ms: float, sun_wm2: float) -> float:
    i = ampacity(spec.conductor, ambient_c, wind_ms, sun_wm2) * spec.bundle * spec.circuits
    return math.sqrt(3) * spec.kv * i * spec.pf / 1000.0


def thermal_caps(router: EnergyRouter, specs: list[LineSpec], weather: dict[tuple[str, str], tuple[float, float, float]] | tuple, nameplate: dict | None = None) -> dict:
    """``weather`` is one (ambient, wind, sun) for all lines or a dict keyed by (a, b). Returns {edge: (nameplate_mw, thermal_mw, used_mw)}."""
    nameplate = nameplate or dict(router.cap)
    out = {}
    for s in specs:
        w = weather[(s.a, s.b)] if isinstance(weather, dict) else weather
        th = thermal_mw(s, *w)
        for e in ((s.a, s.b), (s.b, s.a)):
            if e in router.cap:
                np_mw = nameplate[e]; router.cap[e] = min(np_mw, th)
                out[e] = (np_mw, th, router.cap[e])
    return out
