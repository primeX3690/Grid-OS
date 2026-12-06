"""Link 1 — Layer 1 -> Layer 2: the microsecond telemetry pipeline (immutable stream).

The digital twin produces a state vector every ``period_ms`` (10-50 ms; enforced).  Each sample becomes a signed ledger
transaction (kind "telemetry", payload key/value + the vector) published from the substation's mesh node and replicated
to the other ledger nodes by the gossip layer, so no later edit of a stored value can pass signature validation.

``samples_per_tx`` > 1 groups samples into one signed transaction (fewer signatures at scale); it is off by default.
The pipeline measures what it does: publish cost per sample (software time), and, after ``settle``, how many replicas hold
each transaction.  "Microsecond" in the design note refers to the timestamp resolution of the packet header / PMU frames;
the pipeline period is tens of milliseconds, as the note itself says (10-50 ms state vector).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from gridos.l2_mesh.dag import LedgerError
from gridos.l2_mesh.mesh import MeshNetwork


@dataclass
class PipelineStats:
    samples: int = 0
    tx: int = 0
    publish_us_total: float = 0.0
    replicas_min: int = 0
    period_ms: float = 0.0

    @property
    def publish_us_mean(self) -> float:
        return self.publish_us_total / self.tx if self.tx else 0.0


class TelemetryPipeline:
    def __init__(self, mesh: MeshNetwork, node: str, source: Callable[[float], dict], period_ms: float = 20.0,
                 samples_per_tx: int = 1, key: str = "state"):
        if not 10.0 <= period_ms <= 50.0:
            raise ValueError("state-vector period must be 10-50 ms")
        self.mesh, self.node, self.source = mesh, node, source
        self.period_s, self.k, self.key = period_ms / 1000.0, samples_per_tx, key
        self.stats = PipelineStats(period_ms=period_ms)
        self.tx_ids: list[str] = []
        self._buf: list = []

    def step(self, t: float) -> None:
        vec = self.source(t)
        self.stats.samples += 1
        self._buf.append({"t_ms": round(t * 1000.0, 3), **vec})
        if len(self._buf) < self.k:
            return
        payload = {"key": self.key, "value": float(self._buf[-1].get("f_hz", 0.0)),
                   "samples": self._buf if self.k > 1 else None, **(self._buf[-1] if self.k == 1 else {})}
        t0 = time.perf_counter()
        tx = self.mesh.publish(self.node, "telemetry", payload, t)
        self.stats.publish_us_total += (time.perf_counter() - t0) * 1e6
        self._buf = []
        if tx is not None:
            self.stats.tx += 1
            self.tx_ids.append(tx.tx_id)

    def run(self, t0: float, t1: float, tick_every: int = 5) -> PipelineStats:
        n = int(round((t1 - t0) / self.period_s))
        for i in range(n):
            t = t0 + i * self.period_s
            self.step(t)
            if i % tick_every == 0:
                self.mesh.tick(t)
        self.settle(t1)
        return self.stats

    def settle(self, ts: float, rounds: int = 12) -> None:
        for r in range(rounds):
            self.mesh.tick(ts + r * 0.001)
        self.mesh.anti_entropy()                      # repair anything the lossy gossip dropped
        if self.tx_ids:
            live = [n for n in self.mesh.nodes.values() if n.alive]
            self.stats.replicas_min = min(sum(1 for n in live if tid in n.ledger.txs) for tid in self.tx_ids)


def tamper_detected(mesh: MeshNetwork, node: str, tx_id: str) -> bool:
    """Edit a stored payload on one replica and re-validate it: the signature check must reject the altered record."""
    from gridos.l2_mesh.dag import Tx
    led = mesh.nodes[node].ledger
    tx = led.txs[tx_id]
    forged = Tx(tx.tx_id + "x", tx.issuer, tx.parents, tx.kind, {**tx.payload, "value": tx.payload.get("value", 0) + 0.5},
                tx.ts, tx.sig, tx.seq)
    try:
        led.validate(forged, live=False)
    except LedgerError as e:
        return str(e) == "bad signature"
    return False
