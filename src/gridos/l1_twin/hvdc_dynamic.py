"""Layer 1 — HVDC DC-line transient model (two-terminal VSC link, per-unit on the link rating).

States: DC voltages at both converter buses (capacitor dynamics), cable current (series R-L), PI integrator of the
DC-voltage controller. Terminal A = power control (follows a ramped power order), terminal B = DC-voltage control (absorbs
or supplies whatever keeps Vdc at 1 pu) — this is symmetric, so flow reversal needs no role swap.
Included: converter losses, current limit, AC-voltage-dependent power capability (AC dips), DC over/under-voltage
power runback (VDCOL-style), DC pole-to-pole fault with fast converter blocking, 100 ms dwell and ramped restart.
Not included: switching-level (EMT) detail, cable travelling waves, DC breakers, bipole/pole-to-ground asymmetry —
this is an RMS-level DC-side model with millisecond DC dynamics, integrated at 0.2 ms.
Per-unit: P_base = rating (MW), V_base = 1.0; capacitor time constant `c` = 2*H_c (s); `l` and `r` are the cable L (s) and R (pu).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DCLineModel:
    rating_mw: float = 120.0
    c: float = 0.08                   # 2*H_c: converter DC-capacitor time constant (s)
    l: float = 4.0e-4                 # cable inductance (s, pu)
    r: float = 0.008                  # cable resistance (pu)
    eta: float = 0.994                # converter efficiency (each end)
    i_max: float = 1.3                # converter current limit (pu)
    kp: float = 8.0                   # DC-voltage controller (pu power per pu volt)
    ki: float = 180.0
    p_ramp_pu_s: float = 4.0          # power-order ramp inside the converter control
    v_runback_start: float = 1.10     # DC overvoltage -> power order runback
    v_block: float = 1.30
    dwell_s: float = 0.10             # fault clearing dwell before deblock
    restart_ramp_pu_s: float = 2.0
    dt_int: float = 2.0e-4
    # states
    va: float = 1.0
    vb: float = 1.0
    i: float = 0.0
    integ: float = 0.0
    p_cmd: float = 0.0                # internal ramped order (pu)
    blocked: bool = False
    fault: bool = False
    _clear_t: float | None = None
    t: float = 0.0
    p_a_pu: float = 0.0               # AC power drawn at A (pu)
    p_b_pu: float = 0.0               # AC power injected at B (pu)
    log: list = field(default_factory=list)

    def inject_fault(self, on: bool) -> None:
        if on and not self.fault:
            self.log.append((round(self.t, 4), "DC_FAULT", "pole-to-pole fault at terminal A"))
        if not on and self.fault:
            self._clear_t = self.t
            self.log.append((round(self.t, 4), "FAULT_CLEARED", f"deblock after {self.dwell_s:.2f} s dwell"))
        self.fault = on

    def _eff(self, p: float, rectifying: bool) -> float:
        return self.eta if ((p >= 0) == rectifying) else 1.0 / self.eta

    def step(self, dt: float, p_order_mw: float, vac_a: float = 1.0, vac_b: float = 1.0):
        """Advance dt seconds; returns (P_a MW drawn at A, P_b MW injected at B)."""
        n = max(1, int(round(dt / self.dt_int)))
        h = dt / n
        p_ord = max(-1.0, min(1.0, p_order_mw / self.rating_mw))
        for _ in range(n):
            self.t += h
            # --- protection / blocking ---------------------------------------------------------------
            if self.fault and not self.blocked:
                self.blocked = True
                self.log.append((round(self.t, 4), "BLOCK", "converters blocked on DC fault"))
            if (not self.fault) and self.blocked and self._clear_t is not None and self.t - self._clear_t >= self.dwell_s:
                self.blocked, self._clear_t, self.p_cmd = False, None, 0.0
                self.log.append((round(self.t, 4), "DEBLOCK", "restart ramp"))
            if max(self.va, self.vb) > self.v_block and not self.blocked:
                self.blocked = True
                self.log.append((round(self.t, 4), "BLOCK", f"DC overvoltage {max(self.va, self.vb):.2f} pu"))
            # --- power order with runback -------------------------------------------------------------
            run = max(0.0, min(1.0, (self.v_block - max(self.va, self.vb)) / (self.v_block - self.v_runback_start)))
            target = p_ord * run
            ramp = (self.restart_ramp_pu_s if self._recent_restart() else self.p_ramp_pu_s) * h
            self.p_cmd += max(-ramp, min(ramp, target - self.p_cmd))
            # --- converter powers ---------------------------------------------------------------------
            if self.blocked:
                pa = pb = 0.0
                self.integ = 0.0
            else:
                la = min(1.0, self.i_max * self.va * min(1.0, max(vac_a, 0.0)))                  # MVA rating and AC-voltage-dependent current limit
                lb = min(1.0, self.i_max * self.vb * min(1.0, max(vac_b, 0.0)))
                pa = max(-la, min(la, self.p_cmd))                                              # A: power control
                pb_raw = self.p_cmd + self.kp * (self.vb - 1.0) + self.integ                    # B: feed-forward + DC-voltage PI
                pb = max(-lb, min(lb, pb_raw))
                if pb == pb_raw:                                                                # anti-windup
                    self.integ = max(-1.0, min(1.0, self.integ + self.ki * (self.vb - 1.0) * h))
            self.p_a_pu, self.p_b_pu = pa, pb
            # --- DC network ---------------------------------------------------------------------------
            ic_a = pa * self._eff(pa, True) / max(self.va, 0.05)
            ic_b = pb * self._eff(pb, False) / max(self.vb, 0.05)
            if self.fault:
                self.va += (-self.va / 0.004) * h                                    # fault short-circuits terminal A bus
                dv_b = (self.i - ic_b) / self.c
                self.i += ((self.va - self.vb) - self.r * self.i) / self.l * h
                self.vb += dv_b * h
            else:
                dva = (ic_a - self.i) / self.c
                dvb = (self.i - ic_b) / self.c
                di = ((self.va - self.vb) - self.r * self.i) / self.l
                self.va += dva * h; self.vb += dvb * h; self.i += di * h
            self.va = max(self.va, 0.0); self.vb = max(self.vb, 0.0)
        return self.p_a_pu * self.rating_mw, self.p_b_pu * self.rating_mw

    def _recent_restart(self) -> bool:
        return bool(self.log) and self.log[-1][1] == "DEBLOCK"
