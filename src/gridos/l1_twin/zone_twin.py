"""Substation / feeder-level zonal twin and bidirectional DER gateway (V4 layer 1).

Consumes canonical `Sample`s (any protocol, via the PAL), keeps the latest good value per point with staleness supervision, aggregates per feeder, cross-checks the
substation energy balance (a feeder meter that disagrees with the transformer is flagged, not trusted), and turns upper-layer DER requests into gated canonical commands
(`CommandGate`) after the local DER rules (volt-var, apparent-power limit from `der_gateway`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from gridos.l1_twin.der_gateway import limit_apparent, volt_var
from gridos.l1_twin.pal import Command, CommandGate, CommandRejected, Quality, Sample


@dataclass
class Feeder:
    id: str
    p_point: str
    q_point: str | None = None
    v_point: str | None = None
    der_ids: list[str] = field(default_factory=list)


@dataclass
class Der:
    id: str
    p_cmd_point: str
    q_cmd_point: str | None
    s_kva: float
    p_meas_point: str | None = None


@dataclass
class FeederState:
    p_kw: float
    q_kvar: float
    v_pu: float | None
    good: bool


class ZonalTwin:
    def __init__(self, transformer_p_point: str, feeders: list[Feeder], ders: list[Der], gate: CommandGate, stale_after_s: float = 10.0,
                 balance_tol_frac: float = 0.05, balance_tol_kw: float = 20.0) -> None:
        self.tp, self.feeders = transformer_p_point, {f.id: f for f in feeders}
        self.ders = {d.id: d for d in ders}
        self.gate, self.stale_after = gate, stale_after_s
        self.tol_frac, self.tol_kw = balance_tol_frac, balance_tol_kw
        self.latest: dict[str, Sample] = {}
        self.dropped = 0

    def ingest(self, samples: list[Sample]) -> None:
        for s in samples:
            if s.quality is Quality.INVALID:
                self.dropped += 1                         # never overwrite a good value with an invalid one
                continue
            cur = self.latest.get(s.point)
            if cur is None or s.ts >= cur.ts:
                self.latest[s.point] = s

    def _val(self, point: str | None, now: float) -> float | None:
        s = self.latest.get(point) if point else None
        if s is None or now - s.ts > self.stale_after or s.quality is not Quality.GOOD:
            return None
        return float(s.value)

    def feeder_state(self, fid: str, now: float) -> FeederState:
        f = self.feeders[fid]
        p, q, v = self._val(f.p_point, now), self._val(f.q_point, now), self._val(f.v_point, now)
        return FeederState(p if p is not None else 0.0, q if q is not None else 0.0, v, p is not None)

    def balance_check(self, now: float) -> dict:
        """Sum of feeder P vs transformer P. Returns the residual and the suspect feeders if it exceeds the tolerance and at least one feeder is stale/bad."""
        tp = self._val(self.tp, now)
        st = {fid: self.feeder_state(fid, now) for fid in self.feeders}
        total = sum(s.p_kw for s in st.values())
        if tp is None:
            return {"ok": False, "reason": "transformer measurement unavailable", "residual_kw": None, "suspects": []}
        res = tp - total
        tol = max(self.tol_kw, self.tol_frac * abs(tp))
        bad = [fid for fid, s in st.items() if not s.good]
        return {"ok": abs(res) <= tol, "residual_kw": res, "tolerance_kw": tol, "suspects": bad if abs(res) > tol else []}

    def der_request(self, der_id: str, p_kw: float, q_kvar: float | None, now: float, bus_v_pu: float | None = None) -> list[Command]:
        """Upper-layer request -> local rules -> gated commands. Volt-var overrides a reactive request when the local voltage is known; S is limited to the inverter rating."""
        d = self.ders[der_id]
        if bus_v_pu is not None and d.q_cmd_point:
            q_kvar = volt_var(bus_v_pu) * d.s_kva
        p, q = limit_apparent(p_kw, q_kvar or 0.0, d.s_kva)
        cmds = [self.gate.authorise(d.p_cmd_point, p, now)]
        if d.q_cmd_point and (q_kvar is not None):
            try:
                cmds.append(self.gate.authorise(d.q_cmd_point, q, now))
            except CommandRejected:
                pass                                      # the active-power command stands on its own; the reactive one is refused by the gate
        return cmds
