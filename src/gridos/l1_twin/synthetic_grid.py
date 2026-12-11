"""Synthetic transmission-like networks of any size (for scale tests / benchmarks - NOT a model of a real grid).

Topology: a locality-preserving tree (each bus hangs off a recent neighbour, so the graph stays near-planar like a real transmission system - a random recursive tree would be an
expander, which no real grid is, and would make any direct sparse factorisation explode in fill-in) plus ~30 % short chords for meshing. Generation sits on ~12 % of buses and
is dispatched to match local demand so flows stay local and the Newton iteration converges the way it does on a real, well-planned system."""
from __future__ import annotations

import numpy as np

from .powerflow import Network
from .powerflow import PQ, PV, REF


def make_network(n: int, seed: int = 0, base_mva: float = 100.0, chord_frac: float = 0.3, load_mw: float = 0.4, gen_frac: float = 0.12) -> Network:
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1)
    bus = np.zeros((n, 13))
    bus[:, 0] = ids; bus[:, 1] = PQ; bus[:, 6] = 1
    pd = rng.uniform(0.2, 1.8, n) * load_mw
    bus[:, 2] = pd; bus[:, 3] = pd * 0.3
    bus[:, 7] = 1.0; bus[:, 9] = 230.0; bus[:, 10] = 1; bus[:, 11] = 1.1; bus[:, 12] = 0.9
    bus[0, 1] = REF
    gen_ix = np.flatnonzero(rng.random(n) < gen_frac)
    gen_ix = gen_ix[gen_ix != 0]
    bus[gen_ix, 1] = PV
    # random recursive tree: parent uniform in [0, i)
    child = np.arange(1, n)
    parent = np.maximum(0, child - rng.geometric(1.0 / 6.0, n - 1))
    k = int(chord_frac * n)
    a = rng.integers(0, n, k)
    b = np.clip(a + rng.integers(2, 40, k) * rng.choice([-1, 1], k), 0, n - 1)
    keep = a != b
    f = np.concatenate([parent, a[keep]]); t = np.concatenate([child, b[keep]])
    m = len(f)
    x = rng.uniform(0.012, 0.05, m)
    br = np.zeros((m, 13))
    br[:, 0] = f + 1; br[:, 1] = t + 1; br[:, 2] = x / 8.0; br[:, 3] = x; br[:, 4] = rng.uniform(0.0, 0.02, m)
    br[:, 5] = br[:, 6] = br[:, 7] = 9900.0; br[:, 10] = 1; br[:, 11] = -360; br[:, 12] = 360
    # generation follows load: every bus is assigned to the nearest generator (by index = by tree locality) and each generator covers its catchment's load, so flows stay local
    # and the slack only supplies losses (a real, planned system is dispatched the same way; dumping the imbalance on one slack bus would force GW over a 100k-bus chain)
    allg = np.concatenate([[0], gen_ix])
    allg.sort()
    pos = np.searchsorted(allg, np.arange(n))
    left, right = np.clip(pos - 1, 0, len(allg) - 1), np.clip(pos, 0, len(allg) - 1)
    near = np.where(np.abs(allg[left] - np.arange(n)) <= np.abs(allg[right] - np.arange(n)), left, right)
    cover = np.bincount(near, weights=pd, minlength=len(allg))
    pg = np.zeros(n)
    pg[allg] = cover * 1.005
    g = np.zeros((len(gen_ix) + 1, 21))
    g[:-1, 0] = gen_ix + 1; g[:-1, 1] = pg[gen_ix]; g[:-1, 3] = 9999; g[:-1, 4] = -9999; g[:-1, 5] = 1.0; g[:-1, 6] = base_mva; g[:-1, 7] = 1; g[:-1, 8] = 9999
    g[-1, 0] = 1; g[-1, 3] = 9999; g[-1, 4] = -9999; g[-1, 5] = 1.0; g[-1, 6] = base_mva; g[-1, 7] = 1; g[-1, 8] = 9999
    return Network(f"synthetic-{n}", base_mva, bus, g, br)
