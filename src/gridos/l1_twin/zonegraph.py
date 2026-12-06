"""Layer 1 — general zone graph for the coupled model: k >= 2 frequency areas from one bus-level network.

`partition_zones` splits the network into k generation-bearing zones; `ZoneGraph` finds every pair of zones that share boundary
branches (the edges of the zone graph) and `build_multizone` wires one MultiAreaSystem tie per edge, with stiffness and initial angle
taken from the boundary branches. Exchange can be sub-second (`couple_every_s` = 0.1 or 0.05 s).
Loop-angle consistency (v0.8): with `meshed_angles=True` (default) every zone has ONE angle and a tie's angle is theta_a - theta_b + phi, so
Kirchhoff's voltage law holds around every zone loop at all times, also while a tie is open (all its boundary branches tripped) and when it re-closes;
legacy mode (`meshed_angles=False`) integrates each tie independently, which freezes a tie's angle while it is open and lets the loop sum drift.
Zones remain aggregate single-frequency areas.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gridos.l4_ai.edge_agent import EdgeAgent
from .coupling import CoupledGrid, CoupledSimulation, areas_from_network
from .multiarea import MultiAreaSystem
from .powerflow import Network, partition_zones


@dataclass
class ZoneGraph:
    n_zones: int
    edges: list           # [(za, zb, n_branches)]

    @classmethod
    def from_grid(cls, grid: CoupledGrid) -> "ZoneGraph":
        cnt: dict = {}
        for k in grid.boundary:
            a, b = sorted((int(grid.zone_of[grid._f[k]]), int(grid.zone_of[grid._t[k]])))
            cnt[(a, b)] = cnt.get((a, b), 0) + 1
        return cls(len(grid.names), [(a, b, n) for (a, b), n in sorted(cnt.items())])

    def adjacency(self) -> np.ndarray:
        A = np.zeros((self.n_zones, self.n_zones), int)
        for a, b, n in self.edges:
            A[a, b] = A[b, a] = n
        return A

    @property
    def is_tree(self) -> bool:
        return len(self.edges) == self.n_zones - 1


def build_multizone(net: Network, k: int = 3, couple_every_s: float = 0.5, trip_pct: float = 130.0, trip_delay_s: float = 2.0,
                    agents: bool = True, meshed_angles: bool = True, **grid_kw):
    """Returns (CoupledSimulation, ZoneGraph, agents). Areas get the standard dispatch from `areas_from_network`."""
    zones = partition_zones(net, k)
    areas = areas_from_network(net, zones)
    grid = CoupledGrid(net, areas, zones, trip_pct=trip_pct, trip_delay_s=trip_delay_s, **grid_kw)
    ms = MultiAreaSystem(areas)
    sim = CoupledSimulation(ms, grid, couple_every_s=couple_every_s)
    zg = ZoneGraph.from_grid(grid)
    for a, b, _ in zg.edges:
        sim.add_zone_tie(a, b)
    if meshed_angles and sim.ties:
        ms.enable_zone_angles()
    ag = [EdgeAgent(a, secondary=False, synthetic_inertia=False) for a in areas.values()] if agents else []
    return sim, zg, ag
