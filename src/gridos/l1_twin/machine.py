"""Layer 1 — single machine / infinite bus (SMIB) with excitation: AVR, power system stabiliser (PSS), under-excitation limiter (UEL).

Model (per unit, 3rd order flux-decay with the round-rotor simplification x_q = x'_d, i.e. saliency is neglected):
  d(delta)/dt = w0 * dw                              2H d(dw)/dt = Pm - Pe - D*dw
  T'd0 dE'q/dt = Efd - E'q - (xd - x'd) * Id          (Id = d-axis component of the stator current)
  Exciter: static, with transducer lag   Tr dVm/dt = Vt - Vm,   Ta dEfd/dt = clamp(Ka * Vs) - Efd,
           Vs = Vref - Vm + Vpss + Vuel
  PSS: speed input -> washout Tw -> two lead-lag stages -> gain Ks, output limited to +-Vs_max
  UEL: straight-line P-Q limit  Q >= -(q0 - q1*P);  Vuel = Ku * (Qlim(P) - Q) when Q < Qlim (summed type), zero otherwise
Network: E'q behind x'd and a transformer reactance xa, a fault node (shunt admittance yf, 0 = no fault), then the line xb to the
infinite bus. A bolted fault at the node gives Pe = 0; clearing and a line trip (xb * line_trip_factor) follow the usual
fault -> clear -> post-fault sequence. Terminal Vt, I and the apparent impedance Z = Vt/I are exact algebra of this circuit.
Saturation (v0.8): open-circuit saturation of the flux path, quadratic form Se(E) = B (E - A)^2 / E for E > A (A, B fitted from the usual two points
S(1.0) and S(1.2)); it enters the field equation as  T'd0 dE'q/dt = Efd - E'q (1 + Se(|E'|)) - (xd - x'd) Id,  so at high flux the same Efd gives a
lower E'q and the machine needs more field current for the same terminal voltage. Turbine-governor (v0.8): IEEE TGOV1 — droop 1/R on the speed
deviation, valve lag T1 with valve rate and position limits, reheater lead-lag (T2/T3) and damping Dt, Pm = turbine output; `SMIB.pm` becomes the
load reference. Both are optional and off by default (existing behaviour and the 8-state eigenvalue set are unchanged when off).
Not modelled: stator transients, damper windings, d-axis (saliency) saturation, subtransient dynamics. All parameters illustrative.
"""
from __future__ import annotations
from gridos.nominal import nominal_frequency
from dataclasses import field as _dc_field

import cmath
import math
from dataclasses import dataclass, field

import numpy as np



@dataclass
class AVRParams:
    ka: float = 200.0
    ta: float = 0.02
    tr: float = 0.02
    efd_min: float = -6.0
    efd_max: float = 7.0


@dataclass
class PSSParams:
    enabled: bool = False
    ks: float = 20.0
    tw: float = 10.0
    t1: float = 0.15
    t2: float = 0.03
    t3: float = 0.15
    t4: float = 0.03
    vs_max: float = 0.1


@dataclass
class UELParams:
    enabled: bool = False
    q0: float = 0.15                     # Qlim at P = 0   (pu absorbed, as -q0)
    q1: float = 0.0                      # slope: Qlim(P) = -(q0 - q1 * P)
    ku: float = 30.0
    vu_max: float = 1.0


@dataclass
class SatParams:
    enabled: bool = False
    s10: float = 0.03                    # Se at E = 1.0 pu
    s12: float = 0.40                    # Se at E = 1.2 pu

    def coeffs(self) -> tuple[float, float]:
        """(A, B) of Se(E) = B (E - A)^2 / E. A=1 would mean no saturation below 1.0 pu; s10 = 0 gives A = 1 limit handled as A just under 1."""
        a1, a2 = math.sqrt(1.0 * max(self.s10, 1e-9)), math.sqrt(1.2 * self.s12)
        r = a2 / a1
        A = (r - 1.2) / (r - 1.0)
        return A, (a1 / (1.0 - A)) ** 2

    def se(self, e: float) -> float:
        if not self.enabled:
            return 0.0
        A, B = self.coeffs()
        return B * (e - A) ** 2 / e if e > A else 0.0


@dataclass
class GovParams:
    enabled: bool = False
    r: float = 0.05                      # permanent droop (pu speed / pu power)
    t1: float = 0.15                     # governor / valve servo lag (s)       [0.05 - 0.25 s]
    t2: float = 2.0                      # reheater lead (s)   (T2/T3 = fraction of power from the HP section)
    t3: float = 7.0                      # reheater time constant (s) — long for steam; use t2 = t3 = 0.5 s for a gas/hydro-like response
    dt: float = 0.0                      # turbine damping (pu)
    vmax: float = 1.05                   # valve position limit (pu on machine rating)
    vmin: float = 0.0
    rate_up: float = 0.1                 # valve opening rate limit, pu/s   (~6 %/min coal ... use larger for hydro/gas)
    rate_down: float = 0.5
    deadband_pu: float = 0.0             # speed dead-band (pu), e.g. 0.0002 = +-10 mHz at 50 Hz


@dataclass
class OELParams:
    """Over-excitation limiter: fixed inverse-time thermal characteristic  I^2 t = K  on the field current (pu of the rated-load field current).
    Continuous limit `pickup` (1.15), instantaneous ceiling `ceiling` (1.5) that may be held for `t_ceiling_s` (10 s):  K = (ceiling^2 - pickup^2) t_ceiling.
    Above the pickup the thermal integral grows by (If^2 - pickup^2) dt; at K the limiter forces the field down to the continuous value, and it releases once the
    integral has cooled below `release_frac` K (the cooling rate is `cool` x (pickup^2 - If^2) while below the pickup)."""
    enabled: bool = False
    pickup: float = 1.15
    ceiling: float = 1.5
    t_ceiling_s: float = 10.0
    cool: float = 0.25
    release_frac: float = 0.2

    @property
    def k(self) -> float:
        return (self.ceiling ** 2 - self.pickup ** 2) * self.t_ceiling_s

    def trip_time_s(self, i_pu: float) -> float:
        """Time the characteristic allows at a constant field current (inf at or below the pickup)."""
        return float("inf") if i_pu <= self.pickup else self.k / (i_pu ** 2 - self.pickup ** 2)


@dataclass
class MachineParams:
    h: float = 3.5
    d: float = 0.0
    xd: float = 1.8
    xdp: float = 0.3
    td0p: float = 8.0
    xa: float = 0.15                     # step-up transformer
    xb: float = 0.25                     # line to the infinite bus (two parallel circuits)
    line_trip_factor: float = 2.0        # xb multiplier after one circuit trips
    p0: float = 0.9
    q0: float = 0.3
    vt0: float = 1.0
    f0: float = _dc_field(default_factory=nominal_frequency)


STATE_NAMES = ["delta", "dw", "Eq", "Vm", "Efd", "xw", "x1", "x2", "valve", "turbine"]    # last two exist only with the governor enabled


class SMIB:
    def __init__(self, mp: MachineParams | None = None, avr: AVRParams | None = None, pss: PSSParams | None = None,
                 uel: UELParams | None = None, sat: SatParams | None = None, gov: GovParams | None = None, oel: OELParams | None = None):
        self.mp, self.avr = mp or MachineParams(), avr or AVRParams()
        self.pss, self.uel = pss or PSSParams(), uel or UELParams()
        self.sat, self.gov = sat or SatParams(), gov or GovParams()
        self.oel = oel or OELParams()
        self.oel_integral, self.oel_active, self.oel_events = 0.0, False, []
        self.yf = 0.0                    # shunt fault admittance at the HV bus (pu); 0 = healthy
        self.xb_scale = 1.0
        self.vinf = 1.0
        self.pm = self.mp.p0
        self.vref = 1.0
        self.t = 0.0
        self.x = np.zeros(10 if self.gov.enabled else 8)
        self.log: list = []
        self._init_op()

    # ---- network algebra ------------------------------------------------------------------------------------------
    def network(self, E: complex, vinf: complex | None = None):
        mp = self.mp
        vinf = complex(self.vinf, 0) if vinf is None else vinf
        za, zb = 1j * (mp.xdp + mp.xa), 1j * mp.xb * self.xb_scale
        yf = complex(self.yf, 0)
        vf = (E / za + vinf / zb) / (1 / za + 1 / zb + yf)
        I = (E - vf) / za
        vt = E - 1j * mp.xdp * I
        return I, vt, vf

    def _init_op(self) -> None:
        mp = self.mp
        vt = complex(mp.vt0, 0)
        I = (complex(mp.p0, mp.q0) / vt).conjugate()
        vinf = vt - 1j * (mp.xa + self.mp.xb) * I
        rot = cmath.exp(-1j * cmath.phase(vinf))
        vt, I, vinf = vt * rot, I * rot, vinf * rot
        E = vt + 1j * mp.xdp * I
        delta = cmath.phase(E)
        self.vinf = abs(vinf)
        eq_p = abs(E)
        Irot = I * cmath.exp(-1j * delta)
        Id = -Irot.imag
        efd0 = eq_p * (1.0 + self.sat.se(abs(E))) + (mp.xd - mp.xdp) * Id
        self.x[:8] = [delta, 0.0, eq_p, mp.vt0, efd0, 0.0, 0.0, 0.0]
        if self.gov.enabled:
            self.x[8:10] = [mp.p0, mp.p0]                         # valve and turbine output start at the load reference
        self.vref = mp.vt0 + efd0 / self.avr.ka
        self.pm = mp.p0
        self._vref0, self._efd0 = self.vref, efd0
        self.if_rated = efd0                                      # field current (Efd) at the rated-load starting point = 1.0 pu for the OEL

    # ---- algebraic outputs ----------------------------------------------------------------------------------------
    def outputs(self, x: np.ndarray | None = None) -> dict:
        x = self.x if x is None else x
        delta, eq_p = x[0], x[2]
        E = eq_p * cmath.exp(1j * delta)
        I, vt, vf = self.network(E)
        S = E * I.conjugate()
        # terminal P/Q (the x'd drop absorbs Q only)
        St = vt * I.conjugate()
        Irot = I * cmath.exp(-1j * delta)
        return {"E": E, "I": I, "vt": vt, "vf": vf, "pe": S.real, "p_t": St.real, "q_t": St.imag, "id": -Irot.imag, "iq": Irot.real,
                "vt_mag": abs(vt), "z": (vt / I if abs(I) > 1e-9 else complex(1e9, 0))}

    def q_limit(self, p: float) -> float:
        u = self.uel
        return -(u.q0 - u.q1 * p)

    def _pss_out(self, x, dw):
        p = self.pss
        if not p.enabled:
            return 0.0
        w = dw - x[5]                                            # washout output (Tw s / (1 + Tw s)) * dw
        y1 = x[6] + p.t1 / p.t2 * (w - x[6])
        y2 = x[7] + p.t3 / p.t4 * (y1 - x[7])
        return max(-p.vs_max, min(p.vs_max, p.ks * y2))

    def deriv(self, x: np.ndarray, hard_limits: bool = True) -> np.ndarray:
        mp, a, p = self.mp, self.avr, self.pss
        o = self.outputs(x)
        pe, vt = o["pe"], o["vt_mag"]
        dw = x[1]
        vpss = self._pss_out(x, dw)
        vuel = 0.0
        if self.uel.enabled:
            ql = self.q_limit(o["p_t"])
            if o["q_t"] < ql:
                vuel = min(self.uel.vu_max, self.uel.ku * (ql - o["q_t"]))
        vs = self.vref - x[3] + vpss + vuel
        tgt = a.ka * vs
        if hard_limits:
            cap = a.efd_max
            if self.oel.enabled:
                cap = min(cap, (self.oel.pickup if self.oel_active else self.oel.ceiling) * self.if_rated)
            tgt = max(a.efd_min, min(cap, tgt))
        d = np.zeros(len(x))
        d[0] = 2.0 * math.pi * mp.f0 * dw
        d[1] = (self.mech_power(x) - pe - mp.d * dw) / (2 * mp.h)
        d[2] = (x[4] - x[2] * (1.0 + self.sat.se(abs(o["E"]))) - (mp.xd - mp.xdp) * o["id"]) / mp.td0p
        d[3] = (vt - x[3]) / a.tr
        d[4] = (tgt - x[4]) / a.ta
        if self.gov.enabled:
            g = self.gov
            sp = dw if abs(dw) > g.deadband_pu else 0.0
            tgt_v = max(g.vmin, min(g.vmax, self.pm - sp / g.r))                  # droop acts on the speed deviation; pm = load reference
            dv = (tgt_v - x[8]) / g.t1
            if hard_limits:
                dv = max(-g.rate_down, min(g.rate_up, dv))
                if (x[8] >= g.vmax and dv > 0) or (x[8] <= g.vmin and dv < 0):
                    dv = 0.0
            d[8] = dv
            d[9] = (x[8] - x[9]) / g.t3                                           # reheater: Pturb = x9 + (T2/T3)(valve - x9)
        if p.enabled:
            d[5] = (dw - x[5]) / p.tw
            w = dw - x[5]
            d[6] = (w - x[6]) / p.t2
            y1 = x[6] + p.t1 / p.t2 * (w - x[6])
            d[7] = (y1 - x[7]) / p.t4
        return d

    def mech_power(self, x: np.ndarray | None = None) -> float:
        """Shaft power: the reference `pm` when there is no governor, else the TGOV1 turbine output."""
        x = self.x if x is None else x
        if not self.gov.enabled:
            return self.pm
        g = self.gov
        return x[9] + g.t2 / g.t3 * (x[8] - x[9]) - g.dt * x[1]

    def step(self, dt: float) -> None:
        x = self.x
        k1 = self.deriv(x); k2 = self.deriv(x + 0.5 * dt * k1); k3 = self.deriv(x + 0.5 * dt * k2); k4 = self.deriv(x + dt * k3)
        self.x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.t += dt
        if self.oel.enabled:
            o, i_pu = self.oel, self.x[4] / self.if_rated
            if i_pu > o.pickup:
                self.oel_integral += (i_pu ** 2 - o.pickup ** 2) * dt
            else:
                self.oel_integral = max(0.0, self.oel_integral - o.cool * (o.pickup ** 2 - max(i_pu, 0.0) ** 2) * dt)
            if not self.oel_active and self.oel_integral >= o.k:
                self.oel_active = True
                self.oel_events.append((round(self.t, 3), "OEL_ACTIVE", f"field {i_pu:.2f} pu forced to {o.pickup:.2f} pu"))
            elif self.oel_active and self.oel_integral <= o.release_frac * o.k and i_pu <= o.pickup + 1e-6:
                self.oel_active = False
                self.oel_events.append((round(self.t, 3), "OEL_RELEASE", ""))

    # ---- small-signal analysis -----------------------------------------------------------------------------------
    def eigenvalues(self) -> np.ndarray:
        """Eigenvalues of the linearised model about the initial operating point (limits inactive)."""
        x0 = self.x.copy()
        n = len(x0)
        J = np.zeros((n, n))
        for j in range(n):
            h = 1e-6 * max(1.0, abs(x0[j]))
            e = np.zeros(n); e[j] = h
            J[:, j] = (self.deriv(x0 + e, False) - self.deriv(x0 - e, False)) / (2 * h)
        return np.linalg.eigvals(J)

    def electromechanical_mode(self) -> dict:
        """The oscillatory mode in which the rotor states (delta, dw) participate most (participation factors from the eigenvectors)."""
        x0 = self.x.copy(); n = len(x0)
        J = np.zeros((n, n))
        for j in range(n):
            h = 1e-6 * max(1.0, abs(x0[j]))
            e = np.zeros(n); e[j] = h
            J[:, j] = (self.deriv(x0 + e, False) - self.deriv(x0 - e, False)) / (2 * h)
        ev, V = np.linalg.eig(J)
        W = np.linalg.inv(V)
        part = np.array([sum(abs(V[i, j] * W[j, i]) for i in (0, 1)) for j in range(n)])
        osc = [j for j in range(n) if ev[j].imag > 1e-6]
        j = max(osc, key=lambda k: part[k])
        lam = ev[j]
        return {"lambda": lam, "freq_hz": abs(lam.imag) / (2 * math.pi), "damping_ratio": float(-lam.real / abs(lam)), "participation_rotor": float(part[j])}
