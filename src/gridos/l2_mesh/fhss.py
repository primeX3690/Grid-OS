"""Layer 2 — jam-resistant fallback: keyed frequency hopping and fibre -> radio switch-over.

``HopSequence``  channel for time slot n = HMAC-SHA256(key, n) mod N.  Both ends derive the same sequence from a
                 shared key (distributed through the L2 key establishment) and a slot clock; a jammer without the key
                 can only guess (1/N per slot).
``simulate_link``  slot-level Monte-Carlo of a hopping (or fixed-channel) link under a jammer model:
                 NarrowbandJammer (fixed channel set), SweepJammer, PulsedBroadbandJammer and FollowerJammer
                 (reactive: needs ``reaction_s`` to detect a transmission; defeated when dwell is short).
``radio_fallback``  when optical links are cut, replace those mesh edges by radio edges (only if the pair is within
                 radio range) whose loss is the *measured* loss of the simulated hopping link, so the mesh runs on
                 its existing gossip/anti-entropy code over the degraded medium.

Honest scope: a slot-level model (no RF propagation, no capture effect, no synchronisation acquisition dynamics); real
frequency-hopping radios must be tested against real jammers.  The tests establish the relationships (hopping vs fixed,
short dwell vs follower jammer, repetition coding), not absolute radio performance.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import random
import struct
from dataclasses import dataclass

import networkx as nx


class HopSequence:
    def __init__(self, key: bytes, n_channels: int = 64, dwell_s: float = 0.01):
        self.key, self.n, self.dwell = key, n_channels, dwell_s

    def channel(self, slot: int) -> int:
        d = hmac.new(self.key, struct.pack(">Q", slot), hashlib.sha256).digest()
        return int.from_bytes(d[:8], "big") % self.n

    def slot_of(self, t: float) -> int:
        return int(math.floor(t / self.dwell))


# ---------------------------------------------------------------------------- jammers
class Jammer:
    def jams(self, channel: int, t0: float, t1: float, rng: random.Random) -> bool:
        return False


@dataclass
class NarrowbandJammer(Jammer):
    channels: frozenset

    def jams(self, channel, t0, t1, rng):
        return channel in self.channels


@dataclass
class SweepJammer(Jammer):
    n_channels: int
    dwell_s: float = 0.002

    def jams(self, channel, t0, t1, rng):
        return int(t0 / self.dwell_s) % self.n_channels == channel


@dataclass
class PulsedBroadbandJammer(Jammer):
    """Covers a random fraction of the band each slot (e.g. a power-limited wideband jammer)."""
    fraction: float
    n_channels: int

    def jams(self, channel, t0, t1, rng):
        return rng.random() < self.fraction


@dataclass
class FollowerJammer(Jammer):
    """Detects energy on a channel and jams it ``reaction_s`` later until the dwell ends."""
    reaction_s: float = 0.003
    dwell_s: float = 0.01

    def jams(self, channel, t0, t1, rng):
        dwell_start = math.floor(t0 / self.dwell_s) * self.dwell_s
        return t0 >= dwell_start + self.reaction_s


@dataclass
class LinkStats:
    sent: int
    delivered: int

    @property
    def ratio(self) -> float:
        return self.delivered / self.sent if self.sent else 0.0

    @property
    def loss(self) -> float:
        return 1.0 - self.ratio


def simulate_link(key: bytes = b"k" * 32, n_channels: int = 64, dwell_s: float = 0.01, duration_s: float = 20.0,
                  jammer: Jammer | None = None, packet_s: float = 0.001, hop: bool = True, fixed_channel: int = 0,
                  repeat: int = 1, clock_error_s: float = 0.0, seed: int = 0) -> LinkStats:
    """Continuous traffic: packets back to back; each packet is sent ``repeat`` times on consecutive slots' channels
    (repetition coding); it is delivered if at least one copy is neither jammed nor lost to clock misalignment."""
    rng = random.Random(seed)
    seq = HopSequence(key, n_channels, dwell_s)
    per_slot = max(1, int(dwell_s / packet_s))
    guard_ok = (packet_s + 2 * abs(clock_error_s)) <= dwell_s
    slots = int(duration_s / dwell_s)
    sent = delivered = 0
    s = 0
    while s + repeat <= slots:
        for k in range(per_slot):
            sent += 1
            ok_any = False
            for r in range(repeat):
                slot = s + r
                ch = seq.channel(slot) if hop else fixed_channel
                t0 = slot * dwell_s + k * packet_s
                jammed = jammer.jams(ch, t0, t0 + packet_s, rng) if jammer else False
                if not jammed and guard_ok:
                    ok_any = True
            delivered += ok_any
        s += repeat
    return LinkStats(sent, delivered)


# ---------------------------------------------------------------------------- hybrid mesh
@dataclass
class RadioProfile:
    range_km: float = 25.0
    base_loss: float = 0.05                 # loss with no jammer (fading, collisions)
    key: bytes = b"gridos-fhss-key-0123456789abcdef"
    n_channels: int = 64
    dwell_s: float = 0.005
    repeat: int = 2
    jammer: Jammer | None = None
    sim_seconds: float = 10.0


def radio_loss(profile: RadioProfile, seed: int = 0) -> float:
    st = simulate_link(profile.key, profile.n_channels, profile.dwell_s, profile.sim_seconds, profile.jammer,
                       0.001, True, 0, profile.repeat, 0.0, seed)
    return 1.0 - (1.0 - profile.base_loss) * st.ratio


def radio_fallback(mesh, cut_edges: list, positions_km: dict, profile: RadioProfile, seed: int = 0) -> dict:
    """Cut the listed fibre edges of ``mesh`` (a MeshNetwork) and add radio edges between *any* pair of nodes within
    radio range of each other (not only the cut pair) with the hopping link's loss.  Returns a report."""
    for a, b in cut_edges:
        if mesh.g.has_edge(a, b):
            mesh.g.remove_edge(a, b)
    loss = radio_loss(profile, seed)
    added = []
    names = list(mesh.nodes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if mesh.g.has_edge(a, b):
                continue
            pa, pb = positions_km.get(a), positions_km.get(b)
            if pa is None or pb is None:
                continue
            if math.dist(pa, pb) <= profile.range_km:
                mesh.g.add_edge(a, b, loss=loss, medium="fhss")
                added.append((a, b))
    return {"cut": list(cut_edges), "radio_edges": added, "radio_loss": loss,
            "connected": nx.is_connected(mesh.g), "components": nx.number_connected_components(mesh.g)}
