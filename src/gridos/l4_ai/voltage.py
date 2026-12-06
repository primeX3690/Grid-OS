"""Layer 4 — voltage / reactive control: on-load tap changers, switched shunts, AVR limit tracking.

OLTC   : discrete tap steps with the usual two-stage delay (long first delay, short subsequent) and a deadband.
Shunts : capacitor/reactor banks switched on voltage thresholds with delay.
AVR    : generators hold their voltage set-point (PV buses in the power flow) until the reactive limit is hit; the
         coupled solve converts such buses to PQ (`pv_to_pq`) and reports them as AVR limit events.
Tap convention (MATPOWER): V_to = V_from / tap  ->  raise tap to LOWER the controlled (to-side) voltage.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gridos.l1_twin.powerflow import BS, BR_STATUS, TAP, T_BUS, B_I, Network


@dataclass
class OLTC:
    branch: int
    bus_id: int                      # controlled (to-side) bus id
    vref: float = 1.0
    band: float = 0.015
    step: float = 0.0125
    tmin: float = 0.9
    tmax: float = 1.1
    first_delay_s: float = 30.0
    next_delay_s: float = 5.0
    timer: float = 0.0
    seq: int = 0
    moves: list = field(default_factory=list)

    def update(self, t: float, dt: float, vm: float, net: Network) -> None:
        if not np.isfinite(vm):
            return
        err = vm - self.vref
        if abs(err) <= self.band:
            self.timer, self.seq = 0.0, 0
            return
        self.timer += dt
        if self.timer >= (self.first_delay_s if self.seq == 0 else self.next_delay_s) - 1e-9:
            tap = net.branch[self.branch, TAP] or 1.0
            new = min(self.tmax, max(self.tmin, tap + (self.step if err > 0 else -self.step)))
            if abs(new - tap) > 1e-12:
                net.branch[self.branch, TAP] = new
                self.moves.append((round(t, 2), round(tap, 4), round(new, 4), round(vm, 4)))
            self.timer, self.seq = 0.0, self.seq + 1


@dataclass
class ShuntBank:
    bus_id: int
    mvar_per_step: float = 10.0
    max_steps: int = 4
    v_on: float = 0.96
    v_off: float = 1.04
    delay_s: float = 10.0
    steps_on: int = 0
    timer: float = 0.0
    switchings: list = field(default_factory=list)

    def update(self, t: float, dt: float, vm: float, net: Network, bus_index: int) -> None:
        if not np.isfinite(vm):
            return
        want = 1 if (vm < self.v_on and self.steps_on < self.max_steps) else (-1 if (vm > self.v_off and self.steps_on > 0) else 0)
        if want == 0:
            self.timer = 0.0
            return
        self.timer += dt
        if self.timer >= self.delay_s - 1e-9:
            self.steps_on += want
            net.bus[bus_index, BS] += want * self.mvar_per_step     # BS: Mvar at 1.0 pu, capacitive positive
            self.switchings.append((round(t, 2), "IN" if want > 0 else "OUT", round(vm, 4)))
            self.timer = 0.0


@dataclass
class VoltageController:
    oltcs: list[OLTC] = field(default_factory=list)
    shunts: list[ShuntBank] = field(default_factory=list)

    def step(self, t: float, dt: float, grid, vm_full: np.ndarray) -> None:
        for o in self.oltcs:
            o.update(t, dt, vm_full[grid.ix[o.bus_id]], grid.live)
        for s in self.shunts:
            i = grid.ix[s.bus_id]
            s.update(t, dt, vm_full[i], grid.live, i)

    @property
    def tap_moves(self) -> int:
        return sum(len(o.moves) for o in self.oltcs)


def auto_oltc(net: Network, base_vm: np.ndarray, band: float = 0.015, **kw) -> list[OLTC]:
    """One OLTC per transformer branch (tap != 0/1), regulating its to-side bus at its base-case voltage."""
    ix = {int(b): i for i, b in enumerate(net.bus[:, B_I])}
    out = []
    for k, br in enumerate(net.branch):
        if br[BR_STATUS] > 0 and br[TAP] not in (0.0, 1.0):
            tb = int(br[T_BUS])
            out.append(OLTC(k, tb, vref=round(float(base_vm[ix[tb]]), 3), band=band, **kw))
    return out
