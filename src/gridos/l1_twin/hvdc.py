"""Layer 1/4 — HVDC link model and controls for the coupled model.

Modes
  CONST_P      : follow the power order (ramp limited)
  FREQ_SUPPORT : P = P_order + K * (df_pu_sending - df_pu_receiving)   (frequency-difference / emulated-inertia support)
  EPC (emergency power control): when an area deviates by more than `emergency_hz`, jump toward the full rating in the
                 direction that helps the weak area, with a fast emergency ramp.
Works across asynchronous areas (50 <-> 60 Hz) because it acts on per-unit frequency deviations.
Network side: sending bus draws P; receiving bus injects P - losses. VSC converters also regulate receiving-bus voltage by
reactive injection (proportional, +-q_limit); LCC converters absorb ~50 % of P as reactive power (uncontrolled).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HVDCLink:
    name: str
    from_area: str
    to_area: str
    from_bus: int | None = None
    to_bus: int | None = None
    rating_mw: float = 500.0
    p_order_mw: float = 0.0                 # + : from -> to
    mode: str = "CONST_P"                   # CONST_P | FREQ_SUPPORT
    droop_mw_per_pu: float = 0.0            # MW per pu of frequency-deviation difference
    emergency: bool = True
    emergency_hz: float = 0.5
    ramp_mw_s: float = 50.0
    emergency_ramp_mw_s: float = 500.0
    loss_fixed_mw: float = 1.0
    loss_frac: float = 0.012
    technology: str = "VSC"                 # VSC | LCC
    q_limit_mvar: float = 100.0
    v_ref: float = 1.0
    p_actual: float = 0.0
    q_recv_mvar: float = 0.0
    epc_active: bool = False
    fast: bool = False                      # forced fast ramp (set by L4 automation)
    dynamic: object | None = None           # DCLineModel: DC-side transients instead of the quasi-steady loss model
    p_ac_from_mw: float = 0.0
    p_ac_to_mw: float = 0.0
    log: list = field(default_factory=list)

    def loss_mw(self, p: float | None = None) -> float:
        p = self.p_actual if p is None else p
        return (self.loss_fixed_mw + self.loss_frac * abs(p)) if abs(p) > 1e-9 else 0.0

    def injections(self, p: float | None = None) -> tuple[float, float]:
        """(import at from-end, import at to-end) in MW for power p."""
        if self.dynamic is not None and p is None:
            return -self.p_ac_from_mw, self.p_ac_to_mw
        p = self.p_actual if p is None else p
        loss = self.loss_mw(p)
        return (-p, p - loss) if p >= 0 else (-p - loss, p)

    def set_order(self, p_mw: float) -> None:
        self.p_order_mw = max(-self.rating_mw, min(self.rating_mw, p_mw))

    def regulate_voltage(self, v_recv: float) -> float:
        """VSC receiving-end reactive support (Mvar injected); LCC returns 0 (it consumes instead)."""
        if self.technology != "VSC":
            self.q_recv_mvar = 0.0
        else:
            q = (self.v_ref - v_recv) / 0.05 * self.q_limit_mvar
            self.q_recv_mvar = max(-self.q_limit_mvar, min(self.q_limit_mvar, q))
        return self.q_recv_mvar


@dataclass
class HVDCController:
    links: list[HVDCLink]
    enabled: bool = True

    def step(self, msys, dt: float) -> None:
        contrib: dict = {}
        for L in self.links:
            a, b = msys.areas[L.from_area], msys.areas[L.to_area]
            da = (a.f - a.f_nom) / a.f_nom if a.energized else 0.0
            db = (b.f - b.f_nom) / b.f_nom if b.energized else 0.0
            target = L.p_order_mw
            if self.enabled and L.mode == "FREQ_SUPPORT":
                target += L.droop_mw_per_pu * (da - db)
            L.epc_active = False
            if self.enabled and L.emergency:
                lo = min((da * a.f_nom, "from"), (db * b.f_nom, "to"))
                if lo[0] < -L.emergency_hz:
                    target = L.rating_mw if lo[1] == "to" else -L.rating_mw
                    L.epc_active = True
                    if not L.log or L.log[-1][1] != "EPC":
                        L.log.append((round(msys.t, 2), "EPC", f"{lo[1]}-area at {lo[0]:+.2f} Hz -> order {target:+.0f} MW"))
            target = max(-L.rating_mw, min(L.rating_mw, target))
            if not a.energized and not b.energized:
                target = 0.0
            rate = (L.emergency_ramp_mw_s if (L.epc_active or L.fast) else L.ramp_mw_s) * dt
            L.p_actual += max(-rate, min(rate, target - L.p_actual))
            if L.dynamic is not None:                 # DC-line transients: AC powers come from the DC model
                L.dynamic.rating_mw = L.rating_mw
                L.p_ac_from_mw, L.p_ac_to_mw = L.dynamic.step(dt, L.p_actual, getattr(L, "vac_from", 1.0), getattr(L, "vac_to", 1.0))
                for e in L.dynamic.log[len(getattr(L, "_dlog", [])):]:
                    L.log.append(e)
                L._dlog = list(L.dynamic.log)
            imp_from, imp_to = L.injections()
            contrib[L.from_area] = contrib.get(L.from_area, 0.0) + (imp_from if a.energized else 0.0)
            contrib[L.to_area] = contrib.get(L.to_area, 0.0) + (imp_to if b.energized else 0.0)
        msys.hvdc_import_mw = contrib
