"""GRID-OS service layer: the one, framework-free contract between the engine and anything outside it (a dashboard, a utility's SCADA / EMS, a script).

Nothing in here imports a web framework. ``gridos.api.stdlib_server`` (standard library only) and ``gridos.api.app`` (FastAPI) are thin adapters that translate HTTP / WebSocket
into these calls; a utility that prefers its own transport (OPC UA, IEC 104, a message bus) wraps the same five methods:

    catalog()                        what this installation can do (region, features, scenarios)
    ingest(points)                   measurements in: validated, de-duplicated, voted; returns what was accepted and the supervisor's decision
    status()                         current mode (NORMAL / DEGRADED / SAFE), trusted values, reasons, what is allowed
    command(envelope, cosign=None)   a signed command in: verified by the zero-trust gate, then checked against the mode. The service never actuates: it returns ``release`` and the
                                     integrator forwards it to the real actuator
    run_scenario(name)               a simulation summary (whitelisted names only)

Data in the contract is plain JSON types. The engine never calls the dashboard; the dashboard never reaches into engine internals (``tests/test_architecture.py`` enforces both).
Deny by default: without a trust registry every command is refused; without a token (stdlib server) it listens on loopback only.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict

from gridos import __version__
from gridos.config import OperationMode, operation_status
from gridos.l1_twin.interlock import OperationBlocked, OperationInterlock
from gridos.dataplane.ingest_gateway import IngestGateway, Reading
from gridos.l4_ai.safe_mode import SafeModeSupervisor, SensorGuard, SensorSpec

PROTECTIVE_KINDS = frozenset({"OPEN_BREAKER", "ISOLATE_FEEDER", "SHED_LOAD"})     # still honoured in SAFE mode (they reduce risk; the gate's two-person rule still applies)
DEFAULT_QUANTITIES = {"frequency": SensorSpec(lo=40.0, hi=70.0, max_rate=10.0, stale_s=2.0)}          # always supervised
OPTIONAL_QUANTITIES = {"voltage_pu": SensorSpec(lo=0.0, hi=1.6, max_rate=5.0, stale_s=2.0)}          # supervised from the first reading on (a site without voltage data is not degraded for it)


class ServiceError(ValueError):
    """A request the service refuses to interpret (400-class); never an engine fault."""


class GridOSService:
    def __init__(self, region_cfg=None, gate=None, quantities: dict | None = None, clock=time.time, f_nom: float | None = None, recover_n: int = 20, link_timeout_s: float = 5.0, *,
                 operation_mode: OperationMode | None = None) -> None:
        from gridos import regionconf as R
        self.cfg = region_cfg or R.build("INDIA")
        self.clock, self.gate = clock, gate
        self._interlock = OperationInterlock.for_deployment(operation_mode)
        self._lock = threading.RLock()
        specs = quantities or DEFAULT_QUANTITIES
        guards = {q: SensorGuard(q, sp, min_valid=2, hold_s=2.0, ref_tol=(0.25 if q == "frequency" else 0.1)) for q, sp in specs.items()}
        self.sup = SafeModeSupervisor(guards, link_timeout_s=link_timeout_s, recover_n=recover_n, critical=("frequency",))
        self.gw = IngestGateway(reorder_window_s=0.0, max_future_s=2.0, stale_s=10.0)
        self._latest: dict = {q: {} for q in guards}
        self._refs: dict = {}
        self._link_up = True
        self._last = None
        self.counters = {"points_in": 0, "points_rejected": 0, "commands_in": 0, "commands_refused": 0, "commands_released": 0}

    # ---------------------------------------------------------------- catalog
    def catalog(self) -> dict:
        from gridos.l5_intel.compliance import GRID_CODES
        from gridos.sim import cli
        return {"version": __version__, "region": self.cfg.region, "f_nom_hz": self.cfg.f_nom, "grid_code": self.cfg.grid_code, "features_on": self.cfg.enabled,
                "scenarios": {"core": cli.SCENARIOS, "region": self.cfg.scenarios(), "robustness": cli.V14}, "grid_codes": sorted(GRID_CODES), "quantities": sorted(set(self.sup.guards) | set(OPTIONAL_QUANTITIES))}

    # ---------------------------------------------------------------- measurements
    def ingest(self, points: list) -> dict:
        if not isinstance(points, list) or len(points) > 5000:
            raise ServiceError("points must be a list of at most 5000 objects")
        now = self.clock()
        acc = rej = 0
        reasons: dict = {}
        with self._lock:
            for p in points:
                self.counters["points_in"] += 1
                try:
                    q, s, v = str(p["quantity"]), str(p["sensor"]), p["value"]
                    ts = float(p.get("ts", now)); unit = str(p.get("unit", "Hz" if q == "frequency" else "pu"))
                except (KeyError, TypeError, ValueError):
                    rej += 1; reasons["malformed"] = reasons.get("malformed", 0) + 1; self.counters["points_rejected"] += 1; continue
                if q not in self.sup.guards and q in OPTIONAL_QUANTITIES:
                    self.sup.guards[q] = SensorGuard(q, OPTIONAL_QUANTITIES[q], min_valid=2, hold_s=2.0, ref_tol=0.1); self._latest[q] = {}
                if q not in self.sup.guards:
                    rej += 1; reasons["unknown_quantity"] = reasons.get("unknown_quantity", 0) + 1; self.counters["points_rejected"] += 1; continue
                if s == "__reference__":                                              # an independent estimate (physics prediction, PMU on another network)
                    try:
                        self._refs[q] = float(v)
                    except (TypeError, ValueError):
                        pass
                    continue
                before = dict(self.gw.rejects)
                try:
                    ok = self.gw.push(Reading(f"{q}/{s}", ts, v, unit), now)
                except Exception:
                    ok = False; self.gw.rejects["push_error"] += 1
                if ok:
                    acc += 1; self._latest[q][s] = (float(v), ts)
                    continue
                rej += 1; self.counters["points_rejected"] += 1
                why = next((k for k in self.gw.rejects if self.gw.rejects[k] != before.get(k, 0)), "rejected"); reasons[why] = reasons.get(why, 0) + 1
                if why != "duplicate":
                    self._latest[q][s] = (float("nan"), ts)                          # a faulty reading is a sensor fault the supervisor must see, not silence
            self.gw.buf.clear()
            if sum(len(x) for x in self.gw.seen.values()) > 200_000:                  # bounded memory for a service that runs for months
                self.gw.seen.clear()
            d = self._evaluate(now)
        return {"accepted": acc, "rejected": rej, "reject_reasons": reasons, "decision": d}

    def link(self, up: bool) -> dict:
        with self._lock:
            self._link_up = bool(up)
            return self._evaluate(self.clock())

    def _evaluate(self, now: float) -> dict:
        sensors = {q: dict(v) for q, v in self._latest.items()}
        dec = self.sup.step(now, sensors, link_up=self._link_up, references=dict(self._refs))
        self._last = {"t": now, "mode": dec.mode.name, "values": dec.values, "reasons": dec.reasons[:20], "allowed": sorted(dec.allowed), "setpoint_policy": dec.setpoint_policy, "link_up": self._link_up}
        return self._last

    def status(self) -> dict:
        with self._lock:
            d = self._evaluate(self.clock())
            return {**d, **self.operation_status(), "counters": dict(self.counters), "gate_log_len": len(self.gate.log) if self.gate else None, "gate_log_intact": self.gate.verify_log() if self.gate else None}

    def operation_status(self) -> dict:
        return operation_status(self._interlock.operation_mode)

    # ---------------------------------------------------------------- commands
    def command(self, envelope: dict, cosign: dict | None = None) -> dict:
        with self._lock:
            self.counters["commands_in"] += 1
            now = self.clock()
            if self.gate is None:
                self.counters["commands_refused"] += 1
                return {"accepted": False, "release": False, "reason": "no trust registry configured (deny by default)"}
            ok = self.gate.authorise(envelope, cosign)
            if not ok:
                why = self.gate.log[-1]["why"]
                self.sup.report_spoof(now, why); self.counters["commands_refused"] += 1
                return {"accepted": False, "release": False, "reason": why, "mode": self._evaluate(now)["mode"]}
            d = self._evaluate(now)
            kind = envelope["cmd"]["kind"]
            try:
                self._interlock.check("service", kind, str(envelope["cmd"].get("target", "")), envelope["cmd"].get("value"), ts=now)
            except OperationBlocked as exc:
                self.counters["commands_refused"] += 1
                return {"accepted": True, "release": False, "reason": str(exc), "mode": d["mode"],
                        "recommendation": asdict(exc.recommendation), **self.operation_status()}
            if "remote_dispatch" not in d["allowed"] and kind not in PROTECTIVE_KINDS:
                self.counters["commands_refused"] += 1
                return {"accepted": True, "release": False, "reason": f"mode {d['mode']}: remote orders are refused (signature was valid)", "mode": d["mode"]}
            out = {"accepted": True, "release": True, "reason": "ok", "mode": d["mode"]}
            if kind == "SET_POINT" and isinstance(envelope["cmd"].get("value"), (int, float)):
                tgt = str(envelope["cmd"]["target"])
                out["value"] = self.sup.filter_setpoints({tgt: envelope["cmd"]["value"]}).get(tgt)
            self.counters["commands_released"] += 1
            return out

    def remember_setpoints(self, sp: dict) -> None:
        with self._lock:
            self.sup.remember_setpoints(sp)

    # ---------------------------------------------------------------- simulations
    def run_scenario(self, name: str) -> dict:
        from gridos.sim import cli
        allowed = set(cli.SCENARIOS + cli.V07 + cli.V08 + cli.V09 + cli.V10 + cli.V11 + cli.V12 + cli.V13 + cli.V14)
        if name not in allowed:
            raise ServiceError(f"unknown scenario {name!r}")
        import json
        r = cli._summary(name)
        return json.loads(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
