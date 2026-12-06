"""Link 4 — Layer 4 <-> Layer 5: macro strategic polling (up) and configuration feed (down).

Up:   ``MacroPoller`` collects an aggregate snapshot from every Layer-4 area every ``period_s`` (1 s .. 60 s) — frequency,
      load, generation, renewable share, storage state of charge — the input to forecasting and policy.
Down: ``AdvisoryEngine`` turns a forecast advisory (e.g. "solar in area X drops 20 % within 2 hours") into a *signed
      config bundle* (higher reserve margin, higher storage target) through the fleet authority; the edge accepts it only
      inside its local safety envelope (l5_intel/fleet.py).  The advisory changes set-points; it never writes actuators.
"""
from __future__ import annotations

from dataclasses import dataclass

from gridos.l1_twin.area import Area
from gridos.l5_intel.fleet import ConfigBundle, EdgeUpdater, FleetAuthority


@dataclass
class MacroSnapshot:
    t: float
    area: str
    f_hz: float
    load_mw: float
    gen_mw: float
    renewable_share: float
    soc_mean: float


class MacroPoller:
    def __init__(self, areas: dict[str, Area], period_s: float = 5.0):
        if not 1.0 <= period_s <= 60.0:
            raise ValueError("macro polling period must be 1-60 s")
        self.areas, self.period_s = areas, period_s
        self.history: list[MacroSnapshot] = []
        self._next = 0.0

    def poll(self, t: float) -> list[MacroSnapshot]:
        if t + 1e-9 < self._next:
            return []
        self._next = t + self.period_s
        out = []
        for n, a in self.areas.items():
            soc = sum(b.soc for b in a.batteries) / len(a.batteries) if a.batteries else 0.0
            out.append(MacroSnapshot(t, n, a.f, a.load_mw, a.generation_mw, a.renewable_share, soc))
        self.history += out
        return out


@dataclass
class Advisory:
    area: str
    kind: str                 # SOLAR_DROP | WIND_DROP | DEMAND_RISE
    magnitude_frac: float     # 0.2 = 20 %
    lead_time_h: float
    text: str = ""


class AdvisoryEngine:
    def __init__(self, authority: FleetAuthority, base_reserve: float = 0.10, base_soc_target: float = 0.5):
        self.auth, self.base_reserve, self.base_soc = authority, base_reserve, base_soc_target

    def bundle_for(self, adv: Advisory, renewable_share: float, now: float, ttl_s: float | None = None) -> ConfigBundle:
        """More expected shortfall (drop x renewable share) -> more reserve and a fuller storage target; bounded and signed."""
        exposure = adv.magnitude_frac * max(renewable_share, 0.0)
        params = {"reserve_margin": round(min(self.base_reserve + 0.6 * exposure, 0.5), 4),
                  "storage_soc_target": round(min(self.base_soc + 1.2 * exposure, 0.9), 4)}
        ttl = ttl_s if ttl_s is not None else (adv.lead_time_h + 3.0) * 3600.0
        return self.auth.issue(params, now=now, ttl_s=ttl, note=adv.text or f"{adv.kind} {adv.magnitude_frac:.0%} in {adv.lead_time_h} h ({adv.area})")

    def push(self, adv: Advisory, renewable_share: float, edge: EdgeUpdater, now: float) -> ConfigBundle:
        b = self.bundle_for(adv, renewable_share, now)
        edge.apply(b, now)
        return b
