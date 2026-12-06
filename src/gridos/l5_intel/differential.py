"""Virtual differential grid mapping (design note: catch leakage between big and small transformers from the control room).

A tree of metered nodes (substation -> feeder -> distribution transformer -> consumers). For every node that has a meter AND metered children,
the energy balance over an interval is

    residual = E_in - sum(E_children) - E_technical_loss(R, I, dt)

The technical loss is computed from the line resistance and the measured flow (3 I^2 R dt), NOT assumed zero: of a "500 in, 460 out" the physics
already explains part of the 40 (that part is not theft). The residual is compared with the measurement uncertainty that follows from the meters'
accuracy classes (root-sum-square of class x energy); only a residual that is persistent (windowed sum) and larger than ``k`` times that uncertainty is
flagged. The finding is LOCALISED TO THE UNMETERED SPAN between a flagged node and its children (a feeder section, a transformer's LV network), not to a
GPS point: a coordinate is available only as far as meters and asset registers give one.
Capacitor banks do not remove theft; they cut the technical (reactive) part (``l4_ai.reactive``), so the action here is an inspection order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    name: str
    parent: str | None = None
    meter_class: float | None = None        # accuracy class in % (0.2, 0.5, 1.0, 2.0); None = not metered
    r_ohm: float = 0.0                      # resistance of the span between this node's meter and its children's meters (per phase, 3-phase balanced)
    kv: float = 11.0                        # line-to-line kV of that span
    pf: float = 0.9
    location: tuple | None = None           # (lat, lon) of the node if the asset register has it


@dataclass
class Finding:
    node: str
    residual_kwh: float
    technical_loss_kwh: float
    uncertainty_kwh: float
    ratio: float
    span: str
    location: tuple | None


class GridTree:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}

    def add(self, n: Node) -> Node:
        self.nodes[n.name] = n
        return n

    def children(self, name: str) -> list[Node]:
        return [n for n in self.nodes.values() if n.parent == name]

    def metered_descendants(self, name: str) -> list[Node]:
        """The nearest metered nodes below ``name`` (stop descending at each meter)."""
        out = []
        for c in self.children(name):
            if c.meter_class is not None:
                out.append(c)
            else:
                out += self.metered_descendants(c.name)
        return out


def technical_loss_kwh(e_in_kwh: np.ndarray, node: Node, dt_h: float) -> np.ndarray:
    """3 I^2 R dt with I from the interval's mean power (E/dt), line-to-line voltage and power factor."""
    p_kw = e_in_kwh / dt_h
    i_a = p_kw * 1000.0 / (math.sqrt(3) * node.kv * 1000.0 * node.pf)
    return 3.0 * i_a ** 2 * node.r_ohm * dt_h / 1000.0


def analyse(tree: GridTree, energy_kwh: dict[str, np.ndarray], dt_h: float = 0.25, window: int = 96, k: float = 3.0) -> list[Finding]:
    """energy_kwh[name] = metered energy entering that node, one value per interval. Returns findings, largest ratio first."""
    out = []
    for n in tree.nodes.values():
        if n.meter_class is None or n.name not in energy_kwh:
            continue
        kids = [c for c in tree.metered_descendants(n.name) if c.name in energy_kwh]
        if not kids:
            continue
        e_in = energy_kwh[n.name]; e_kids = sum(energy_kwh[c.name] for c in kids)
        loss = technical_loss_kwh(e_in, n, dt_h)
        resid = e_in - e_kids - loss
        w = min(window, len(resid))
        ones = np.ones(w)
        tot_resid = np.convolve(resid, ones, mode="valid")
        # meter-class error is a bound that scales with the energy measured in the window (systematic), combined root-sum-square
        sq = (n.meter_class / 100.0 * np.convolve(e_in, ones, mode="valid")) ** 2
        for c in kids:
            sq = sq + (c.meter_class / 100.0 * np.convolve(energy_kwh[c.name], ones, mode="valid")) ** 2
        unc_w = np.sqrt(sq)
        ratio = tot_resid / np.maximum(unc_w, 1e-12)
        j = int(np.argmax(ratio))
        if ratio[j] > k:
            out.append(Finding(n.name, float(tot_resid[j]), float(loss[j:j + w].sum()), float(unc_w[j]), float(ratio[j]), f"unmetered span {n.name} -> {{{', '.join(c.name for c in kids)}}}", n.location))
    return sorted(out, key=lambda f: -f.ratio)


def line_balance(e_send_kwh: float, e_recv_kwh: float, r_ohm: float, kv: float, pf: float, dt_h: float, class_send: float = 0.2, class_recv: float = 0.2) -> dict:
    """Substation A -> substation B: is the gap more than the I^2R loss plus meter uncertainty? (the note's 100 sent, 80 received)"""
    node = Node("line", r_ohm=r_ohm, kv=kv, pf=pf)
    loss = float(technical_loss_kwh(np.array([e_send_kwh]), node, dt_h)[0])
    gap = e_send_kwh - e_recv_kwh
    unc = math.sqrt((class_send / 100 * e_send_kwh) ** 2 + (class_recv / 100 * e_recv_kwh) ** 2)
    return {"gap_kwh": gap, "technical_loss_kwh": loss, "unexplained_kwh": gap - loss, "uncertainty_kwh": unc, "alert": (gap - loss) > 3 * unc}
