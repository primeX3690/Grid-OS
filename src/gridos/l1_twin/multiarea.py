"""Layer 1 — multi-area frequency dynamics with AC tie-line swing.

Each AC tie carries P = T * sin(delta), d(delta)/dt = 2*pi*(f_a - f_b). Areas therefore pull each other's
frequency (inertia/governor sharing) and exhibit inter-area oscillation. HVDC / scheduled transfers (from the
L3 router) are added as fixed injections. Semi-implicit update (flows from old delta, delta from new f) keeps
stiff ties stable for omega*dt < 2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .area import Area


@dataclass
class ACTie:
    a: str
    b: str
    stiffness_mw_rad: float
    delta: float = 0.0
    flow_mw: float = 0.0              # a -> b (export from a)
    in_service: bool = True
    phi: float = 0.0                  # constant angle offset (zone-mean angles differ from the boundary-branch angle by the internal drop); see enable_zone_angles


@dataclass
class MultiAreaSystem:
    areas: dict[str, Area]
    ties: list[ACTie] = field(default_factory=list)
    scheduled_import_mw: dict = field(default_factory=dict)     # router schedules
    hvdc_import_mw: dict = field(default_factory=dict)          # written by the HVDC controller
    hvdc: object | None = None
    agc: object | None = None
    t: float = 0.0
    theta: dict | None = None                                   # zone angles (rad); None = every tie integrates its own angle (legacy, exact only for radial zone graphs)

    def add_tie(self, a: str, b: str, stiffness_mw_rad: float, initial_flow_mw: float = 0.0) -> ACTie:
        if abs(self.areas[a].f_nom - self.areas[b].f_nom) > 1e-9:
            raise ValueError("AC ties need equal nominal frequency; use HVDC schedules otherwise")
        t = ACTie(a, b, stiffness_mw_rad, math.asin(max(-1.0, min(1.0, initial_flow_mw / stiffness_mw_rad))))
        t.flow_mw = initial_flow_mw
        self.ties.append(t)
        return t

    # ---- potential-based angles: loop consistency by construction --------------------------------------------------------
    def enable_zone_angles(self) -> dict:
        """Give every area one angle theta_n and set each tie's angle to  delta = theta_a - theta_b + phi  (Kirchhoff's voltage law around every zone
        loop, always). theta is the weighted least-squares fit to the tie angles implied by the initial flows; the part of the angles that no potential can
        represent (the loop residual: initial flows are not mutually consistent on the zone graph) is carried by the constant offsets phi, so initial flows are
        exact and the *change* of every loop angle sum is zero at all times — also while a tie is open, and when it re-closes. Radial graphs: phi = 0."""
        names = list(self.areas)
        ix = {n: i for i, n in enumerate(names)}
        ties = list(self.ties)
        n, m = len(names), len(ties)
        A = np.zeros((m + 1, n))
        y = np.zeros(m + 1)
        for k, t in enumerate(ties):
            A[k, ix[t.a]], A[k, ix[t.b]], y[k] = 1.0, -1.0, t.delta
        A[m, 0] = 1.0                                           # gauge: theta of the first area = 0
        th = np.linalg.lstsq(A, y, rcond=None)[0]
        self.theta = {nm: float(th[ix[nm]]) for nm in names}
        for t in ties:
            t.phi = t.delta - (self.theta[t.a] - self.theta[t.b])
        return self.theta

    def loop_report(self) -> dict:
        """How well the tie angles satisfy Kirchhoff around the zone loops. residual = norm of the loop-space component of (delta - phi): ~0 with zone angles
        on, and it drifts without them whenever a tie is open or an area de-energised. cycles = number of independent zone loops."""
        names = list(self.areas)
        ix = {n: i for i, n in enumerate(names)}
        m = len(self.ties)
        if m == 0:
            return {"cycles": 0, "residual_rad": 0.0, "physical_mismatch_rad": 0.0}
        D = np.zeros((m, len(names)))
        for k, t in enumerate(self.ties):
            D[k, ix[t.a]], D[k, ix[t.b]] = 1.0, -1.0
        proj = np.eye(m) - D @ np.linalg.pinv(D)                # projector onto the cycle space
        d = np.array([t.delta for t in self.ties]); ph = np.array([t.phi for t in self.ties])
        cycles = m - int(np.linalg.matrix_rank(D))
        return {"cycles": int(cycles), "residual_rad": float(np.linalg.norm(proj @ (d - ph))), "physical_mismatch_rad": float(np.linalg.norm(proj @ d))}

    def export_mw(self, name: str) -> float:
        return sum(t.flow_mw if t.a == name else -t.flow_mw for t in self.ties if name in (t.a, t.b) and t.in_service)

    def _write_interchange(self) -> None:
        dyn = {n: 0.0 for n in self.areas}
        for t in self.ties:
            ok = t.in_service and self.areas[t.a].energized and self.areas[t.b].energized
            t.flow_mw = t.stiffness_mw_rad * math.sin(t.delta) if ok else 0.0
            dyn[t.a] -= t.flow_mw
            dyn[t.b] += t.flow_mw
        for n, a in self.areas.items():
            a.tie_import_mw = self.scheduled_import_mw.get(n, 0.0) + self.hvdc_import_mw.get(n, 0.0) + dyn[n]

    def step(self, dt: float) -> None:
        if self.hvdc is not None:
            self.hvdc.step(self, dt)
        self._write_interchange()
        if self.agc is not None:
            self.agc.step(self, dt)
        for a in self.areas.values():
            a.step(dt)
        if self.theta is not None:
            for n, a in self.areas.items():
                if a.energized:
                    self.theta[n] += 2 * math.pi * (a.f - a.f_nom) * dt
            for t in self.ties:
                t.delta = self.theta[t.a] - self.theta[t.b] + t.phi
        else:
            for t in self.ties:
                if t.in_service and self.areas[t.a].energized and self.areas[t.b].energized:
                    t.delta += 2 * math.pi * (self.areas[t.a].f - self.areas[t.b].f) * dt
        self.t += dt
