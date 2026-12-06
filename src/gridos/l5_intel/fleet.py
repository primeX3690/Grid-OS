"""Layer 5 — fleet intelligence and global system updates (top-down configuration of edge nodes).

``FleetAuthority`` signs ``ConfigBundle``s (threshold parameters, controller tunings, UFLS stages, model weights).
``EdgeUpdater`` is what each Layer-4 node runs.  A bundle is applied only if ALL of these hold:

1. the Ed25519 signature verifies against the authority key pinned on the node,
2. its version is strictly newer than the installed one (anti-rollback) and it has not expired,
3. every weight blob matches its SHA3-256 digest,
4. every parameter lies inside the node's **baseline safety envelope** — the envelope is local and not updatable
   through a bundle, so a compromised or mistaken authority cannot push, say, a UFLS stage at 47 Hz or a VCPI trip at 1.5.

``FleetOrchestrator`` rolls a bundle out in stages (canary fraction first), checks a health metric on the canaries after
the apply, and rolls everything back automatically if the metric regresses.  Distribution can ride the L2 mesh (the
bundle digest and signature are published as a ledger transaction; the blob itself goes over the AES-256-GCM channel).
"""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from gridos.l2_mesh.crypto import Identity, canonical, verify


class UpdateError(Exception):
    pass


# --------------------------------------------------------------------------- safety envelope
DEFAULT_ENVELOPE = {
    "rocof_df_hz": (0.1, 1.0), "band_hz": (0.1, 1.0), "band_delay_s": (0.05, 5.0),
    "vcpi_watch": (0.4, 0.95), "vcpi_act": (0.7, 0.98), "phase_deg": (10.0, 60.0),
    "h_virtual_s": (0.0, 15.0), "droop_pu": (0.02, 0.08), "deadband_hz": (0.0, 0.1),
    "reserve_margin": (0.0, 0.5), "storage_soc_target": (0.2, 0.9),
    "ufls_first_hz": (48.5, 49.6), "ufls_last_hz": (47.5, 49.0), "ufls_step_frac": (0.02, 0.15),
}


@dataclass
class SafetyEnvelope:
    limits: dict = field(default_factory=lambda: dict(DEFAULT_ENVELOPE))
    max_weight_abs: float = 1e3

    def check(self, params: dict, weights: dict | None = None) -> list[str]:
        bad = []
        for k, v in params.items():
            if k not in self.limits:
                bad.append(f"{k}: not an allowed parameter")
                continue
            lo, hi = self.limits[k]
            if not (isinstance(v, (int, float)) and np.isfinite(v) and lo <= v <= hi):
                bad.append(f"{k}={v} outside [{lo}, {hi}]")
        if "vcpi_watch" in params and "vcpi_act" in params and params["vcpi_watch"] >= params["vcpi_act"]:
            bad.append("vcpi_watch must be below vcpi_act")
        if "ufls_first_hz" in params and "ufls_last_hz" in params and params["ufls_last_hz"] >= params["ufls_first_hz"]:
            bad.append("ufls_last_hz must be below ufls_first_hz")
        for n, w in (weights or {}).items():
            if not np.all(np.isfinite(w)) or float(np.max(np.abs(w))) > self.max_weight_abs:
                bad.append(f"weights[{n}] not finite or too large")
        return bad


# --------------------------------------------------------------------------- bundle
@dataclass
class ConfigBundle:
    version: int
    issued_s: float
    params: dict
    weights: dict = field(default_factory=dict)         # name -> np.ndarray
    valid_until_s: float | None = None
    note: str = ""
    signature: bytes = b""
    authority: str = ""

    @staticmethod
    def _wblob(w: np.ndarray) -> bytes:
        return np.ascontiguousarray(w, dtype="<f4").tobytes()

    def manifest(self) -> dict:
        return {"v": self.version, "t": self.issued_s, "exp": self.valid_until_s, "p": self.params, "note": self.note,
                "w": {k: {"shape": list(np.shape(v)), "sha3": hashlib.sha3_256(self._wblob(v)).hexdigest()}
                      for k, v in sorted(self.weights.items())}}

    def digest(self) -> str:
        return hashlib.sha3_256(canonical(self.manifest())).hexdigest()

    def to_wire(self) -> bytes:
        d = {"manifest": self.manifest(), "authority": self.authority, "sig": self.signature.hex(),
             "blobs": {k: base64.b64encode(self._wblob(v)).decode() for k, v in self.weights.items()}}
        return json.dumps(d, sort_keys=True).encode()

    @classmethod
    def from_wire(cls, raw: bytes) -> "ConfigBundle":
        d = json.loads(raw)
        m = d["manifest"]
        w = {}
        for k, b64 in d["blobs"].items():
            arr = np.frombuffer(base64.b64decode(b64), dtype="<f4").astype(np.float32)
            w[k] = arr.reshape(m["w"][k]["shape"]) if k in m["w"] else arr
        return cls(m["v"], m["t"], m["p"], w, m["exp"], m.get("note", ""), bytes.fromhex(d["sig"]), d.get("authority", ""))


class FleetAuthority:
    def __init__(self, name: str = "L5-root", ident: Identity | None = None):
        self.name, self.ident = name, ident or Identity(name)
        self._v = 0

    @property
    def public(self) -> bytes:
        return self.ident.public

    def issue(self, params: dict, weights: dict | None = None, now: float = 0.0, ttl_s: float | None = None,
              note: str = "", version: int | None = None) -> ConfigBundle:
        self._v = version if version is not None else self._v + 1
        b = ConfigBundle(self._v, now, dict(params), dict(weights or {}), None if ttl_s is None else now + ttl_s, note,
                         authority=self.name)
        b.signature = self.ident.sign(b.digest().encode())
        return b


# --------------------------------------------------------------------------- edge side
class EdgeUpdater:
    def __init__(self, node: str, authority_public: bytes, envelope: SafetyEnvelope | None = None,
                 on_apply: Callable[[dict, dict], None] | None = None):
        self.node, self.pub = node, authority_public
        self.env = envelope or SafetyEnvelope()
        self.on_apply = on_apply
        self.version = 0
        self.floor = 0                      # highest version ever applied: a rolled-back version is burned
        self.params: dict = {}
        self.weights: dict = {}
        self._prev: list[tuple] = []
        self.log: list[tuple] = []

    def verify(self, b: ConfigBundle, now: float) -> None:
        if not verify(self.pub, b.signature, b.digest().encode()):
            raise UpdateError("signature invalid")
        if b.version <= max(self.version, self.floor):
            raise UpdateError(f"version {b.version} not newer than installed {max(self.version, self.floor)} (rollback/replay refused)")
        if b.valid_until_s is not None and now > b.valid_until_s:
            raise UpdateError("bundle expired")
        man = b.manifest()["w"]
        for k, w in b.weights.items():
            if hashlib.sha3_256(ConfigBundle._wblob(w)).hexdigest() != man[k]["sha3"]:
                raise UpdateError(f"weights[{k}] digest mismatch")
        bad = self.env.check(b.params, b.weights)
        if bad:
            raise UpdateError("outside safety envelope: " + "; ".join(bad))

    def apply(self, b: ConfigBundle, now: float = 0.0) -> None:
        try:
            self.verify(b, now)
        except UpdateError as e:
            self.log.append((now, "REJECT", b.version, str(e)))
            raise
        self._prev.append((self.version, dict(self.params), dict(self.weights)))
        self.version = self.floor = b.version
        self.params = {**self.params, **b.params}
        self.weights = {**self.weights, **b.weights}
        if self.on_apply:
            self.on_apply(self.params, self.weights)
        self.log.append((now, "APPLY", b.version, ""))

    def rollback(self, now: float = 0.0) -> bool:
        if not self._prev:
            return False
        v, p, w = self._prev.pop()
        # a local rollback restores the previous content; ``floor`` keeps the rolled-back version burned
        self.version, self.params, self.weights = v, p, w
        if self.on_apply:
            self.on_apply(self.params, self.weights)
        self.log.append((now, "ROLLBACK", v, ""))
        return True


# --------------------------------------------------------------------------- staged rollout
@dataclass
class RolloutReport:
    version: int
    stage_applied: list
    promoted: bool
    rolled_back: list
    rejected: dict
    canary_health: float | None = None


class FleetOrchestrator:
    def __init__(self, authority: FleetAuthority, nodes: dict[str, EdgeUpdater]):
        self.auth, self.nodes = authority, nodes

    def rollout(self, bundle: ConfigBundle, health: Callable[[EdgeUpdater], float], baseline_health: float,
                max_regression: float = 0.05, canary_frac: float = 0.2, now: float = 0.0) -> RolloutReport:
        """Apply to the canary nodes, measure ``health`` (higher is better), then promote or roll back the canaries."""
        names = sorted(self.nodes)
        k = max(1, int(round(canary_frac * len(names))))
        canary, rest = names[:k], names[k:]
        applied, rejected = [], {}
        for n in canary:
            try:
                self.nodes[n].apply(bundle, now)
                applied.append(n)
            except UpdateError as e:
                rejected[n] = str(e)
        if not applied:
            return RolloutReport(bundle.version, [], False, [], rejected, None)
        h = float(np.mean([health(self.nodes[n]) for n in applied]))
        if h < baseline_health * (1.0 - max_regression):
            for n in applied:
                self.nodes[n].rollback(now)
            return RolloutReport(bundle.version, applied, False, applied, rejected, h)
        for n in rest:
            try:
                self.nodes[n].apply(bundle, now)
                applied.append(n)
            except UpdateError as e:
                rejected[n] = str(e)
        return RolloutReport(bundle.version, applied, True, [], rejected, h)

    @staticmethod
    def publish_to_mesh(mesh, from_node: str, bundle: ConfigBundle, ts: float):
        """Announce the bundle (digest + signature) on the L2 ledger; edge nodes fetch the blob and verify the digest."""
        return mesh.publish(from_node, "config", {"v": bundle.version, "digest": bundle.digest(),
                                                  "sig": bundle.signature.hex(), "auth": bundle.authority}, ts)


def agent_applier(agent) -> Callable[[dict, dict], None]:
    """Build an ``on_apply`` hook that retunes an L4 EdgeAgent (synthetic inertia + UFLS stages) from bundle parameters."""
    from gridos.l4_ai.controllers import SIConfig

    def _apply(params: dict, _weights: dict) -> None:
        cfg = agent.si_cfg
        si = SIConfig(params.get("h_virtual_s", cfg.h_virtual_s), params.get("droop_pu", cfg.droop_pu),
                      params.get("deadband_hz", cfg.deadband_hz), cfg.filter_tau_s)
        stages = None
        if "ufls_first_hz" in params and "ufls_last_hz" in params:
            n = 3
            f1, f3 = params["ufls_first_hz"], params["ufls_last_hz"]
            step = params.get("ufls_step_frac", 0.08)
            stages = [(f1 + (f3 - f1) * i / (n - 1), step) for i in range(n)]
        agent.reconfigure(si, stages)
    return _apply
