"""Layer 4 — safe-mode supervisor: what the software does when its inputs or its links go wrong.

The question a grid operator asks first: "three sensors send wrong data at once, or the network is cut, or someone spoofs commands: what does your software do?"
This module is the answer in code, and it states plainly what it can and cannot see.

Pieces
* ``SensorGuard``  — one physical quantity measured by several redundant sensors (e.g. frequency from 3 PMUs). Each reading is checked on its own (finite number, inside a
  physical range, not stale, not changing faster than physics allows), then the survivors are combined by a median vote. Outliers against the vote are rejected when at least three
  sensors are available. An optional INDEPENDENT reference (a physics prediction, a PMU on another network, a backup dataset) catches the case the vote cannot: when most or all
  sensors agree with each other but not with reality (a coordinated / stealthy attack, a common-mode fault). Without such a reference, sensors that lie *together and consistently*
  are not detectable by any software: ``tests/test_robustness_safe_mode.py`` shows both cases.
* ``SafeModeSupervisor`` — NORMAL -> DEGRADED -> SAFE state machine over all guards, the link state, the voltage and spoof reports. It never raises on bad input: every
  failure becomes a reason string and a more conservative mode. Leaving SAFE needs ``recover_n`` consecutive clean steps (hysteresis) so a flapping sensor cannot toggle the plant.
* What each mode allows (``Decision.allowed``):
    NORMAL    everything: remote dispatch, AGC, market orders, discretionary control, local protection
    DEGRADED  local protection + AGC on the voted value; remote dispatch only if the link is up; setpoint changes rate-limited (``max_step_frac``)
    SAFE      local protection ONLY (UFLS, relay trips, synthetic inertia). Setpoints frozen at the last value judged good, remote/market/discretionary commands refused, alarm raised.
  Protection is never disabled by this module: a safe mode that switched off the under-frequency scheme would be the failure it is meant to prevent.

Not claimed: this is a supervisory layer in software. It is not a certified safety function (IEC 61508 / SIL), it does not replace relay hardware, and its thresholds are defaults
to be set from the plant's grid code and sensor datasheets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum


class Mode(IntEnum):
    NORMAL = 0
    DEGRADED = 1
    SAFE = 2


@dataclass
class SensorSpec:
    lo: float                       # physical lower bound of the quantity
    hi: float                       # physical upper bound
    max_rate: float                 # largest credible |d value / dt| per second (frequency: ~10 Hz/s is far beyond any real event)
    stale_s: float = 2.0            # a reading older than this is not used
    outlier_tol: float = 0.0        # |reading - vote| above this is an outlier when >= 3 sensors are valid (0 = derive from the spread)


@dataclass
class VoteResult:
    value: float | None             # voted value, None when not enough trusted sensors
    trusted: list
    rejected: dict                  # sensor name -> reason
    n_valid: int
    held: bool = False              # True if ``value`` is the last good value being held, not a fresh vote
    reference_disagrees: bool = False


class SensorGuard:
    """Redundant sensors of one quantity -> one trusted value, with every rejection explained."""

    def __init__(self, name: str, spec: SensorSpec, min_valid: int = 2, hold_s: float = 2.0, ref_tol: float | None = None):
        self.name, self.spec, self.min_valid, self.hold_s, self.ref_tol = name, spec, min_valid, hold_s, ref_tol
        self._last: dict[str, tuple[float, float]] = {}      # sensor -> (t, value) of the last ACCEPTED reading
        self.last_good: float | None = None
        self.last_good_t: float = -1e18

    def update(self, t: float, readings: dict, reference: float | None = None) -> VoteResult:
        sp = self.spec
        rejected: dict[str, str] = {}
        ok: dict[str, float] = {}
        for k, rd in readings.items():
            v, ts = (rd if isinstance(rd, tuple) else (rd, t))          # (value, event time) or just a value
            if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
                rejected[k] = "missing_or_not_a_number"; continue
            if not math.isfinite(v):
                rejected[k] = "non_finite"; continue
            if t - ts > sp.stale_s:
                rejected[k] = "stale"; continue
            if ts > t + 1.0:
                rejected[k] = "future_timestamp"; continue
            if not (sp.lo <= v <= sp.hi):
                rejected[k] = "out_of_range"; continue
            prev = self._last.get(k)
            if prev is not None and t > prev[0]:
                rate = abs(v - prev[1]) / (t - prev[0])
                if rate > sp.max_rate:
                    rejected[k] = "rate_of_change"; continue
            ok[k] = float(v)
        if len(ok) >= 3:                                              # outlier rejection needs a majority to mean anything
            vals = sorted(ok.values()); med = vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2])
            tol = sp.outlier_tol or max(3.0 * 1.4826 * _mad(vals, med), 0.002 * (sp.hi - sp.lo))
            for k in [k for k, v in ok.items() if abs(v - med) > tol]:
                rejected[k] = "outlier_vs_vote"; ok.pop(k)
        for k, v in ok.items():
            self._last[k] = (t, v)
        if len(ok) >= self.min_valid:
            vals = sorted(ok.values()); n = len(vals)
            val = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
            disagree = False
            if reference is not None and self.ref_tol is not None and math.isfinite(reference) and abs(val - reference) > self.ref_tol:
                disagree = True
            if not disagree:
                self.last_good, self.last_good_t = val, t
            return VoteResult(val, sorted(ok), rejected, n, False, disagree)
        held = self.last_good is not None and (t - self.last_good_t) <= self.hold_s
        return VoteResult(self.last_good if held else None, sorted(ok), rejected, len(ok), held, False)


def _mad(vals: list, med: float) -> float:
    dev = sorted(abs(v - med) for v in vals)
    n = len(dev)
    return dev[n // 2] if n % 2 else 0.5 * (dev[n // 2 - 1] + dev[n // 2])


@dataclass
class Decision:
    t: float
    mode: Mode
    values: dict                    # quantity -> trusted value (or None)
    reasons: list
    allowed: frozenset
    setpoint_policy: str            # "free" | "rate_limited" | "frozen"
    events: list = field(default_factory=list)


ALL_ACTIONS = frozenset({"protection", "synthetic_inertia", "agc", "remote_dispatch", "market_orders", "discretionary"})


class SafeModeSupervisor:
    def __init__(self, guards: dict, link_timeout_s: float = 5.0, v_degraded_pu: float = 0.90, v_safe_pu: float = 0.70, v_hold_s: float = 1.0,
                 spoof_limit: int = 3, spoof_window_s: float = 10.0, recover_n: int = 20, critical: tuple = ("frequency",), max_step_frac: float = 0.05):
        self.guards, self.link_timeout_s = guards, link_timeout_s
        self.v_degraded_pu, self.v_safe_pu, self.v_hold_s = v_degraded_pu, v_safe_pu, v_hold_s
        self.spoof_limit, self.spoof_window_s, self.recover_n = spoof_limit, spoof_window_s, recover_n
        self.critical, self.max_step_frac = tuple(critical), max_step_frac
        self.mode = Mode.NORMAL
        self.log: list = []
        self._spoofs: list[float] = []
        self._link_last_ok = 0.0
        self._v_low_since: float | None = None
        self._v_collapse_since: float | None = None
        self._clean = 0
        self._latched = False
        self.last_setpoints: dict = {}

    # ---- inputs other than sensors ----
    def report_spoof(self, t: float, kind: str = "bad_command") -> None:
        """Call whenever a command gate / signature check / replay window refuses something (forged, replayed, stale, out of role)."""
        self._spoofs.append(t)
        self.log.append((t, "SPOOF_REPORT", kind))

    def remember_setpoints(self, sp: dict) -> None:
        """The setpoints the plant is running on now; SAFE mode freezes exactly these."""
        self.last_setpoints = dict(sp)

    def acknowledge(self, t: float) -> None:
        """An operator releases a latched SAFE (only when ``latch_safe`` was used, see ``step``)."""
        self._latched = False
        self.log.append((t, "OPERATOR_ACK", "latch released"))

    # ---- the step ----
    def step(self, t: float, sensors: dict, link_up: bool = True, voltage_pu: float | None = None, references: dict | None = None, latch_safe: bool = False) -> Decision:
        """``sensors``: quantity -> {sensor name: value or (value, event_time)}. Never raises on malformed input."""
        reasons: list[str] = []
        values: dict = {}
        worst = Mode.NORMAL
        refs = references or {}
        for q, g in self.guards.items():
            try:
                res = g.update(t, sensors.get(q, {}) or {}, refs.get(q))
            except Exception as e:                                   # a malformed container must degrade the system, not crash it
                reasons.append(f"{q}:guard_error:{type(e).__name__}"); values[q] = None
                worst = max(worst, Mode.SAFE if q in self.critical else Mode.DEGRADED); continue
            values[q] = res.value
            for s, why in res.rejected.items():
                reasons.append(f"{q}:{s}:{why}")
            if res.reference_disagrees:
                reasons.append(f"{q}:vote_disagrees_with_independent_reference")
                worst = max(worst, Mode.SAFE if q in self.critical else Mode.DEGRADED)
            elif res.value is None:
                reasons.append(f"{q}:no_trusted_value")
                worst = max(worst, Mode.SAFE if q in self.critical else Mode.DEGRADED)
            elif res.held:
                reasons.append(f"{q}:holding_last_good")
                worst = max(worst, Mode.DEGRADED)
            elif res.rejected:
                worst = max(worst, Mode.DEGRADED)
        # link
        if link_up:
            self._link_last_ok = t
        elif t - self._link_last_ok > self.link_timeout_s:
            reasons.append("link_down"); worst = max(worst, Mode.DEGRADED)
        # voltage
        v = voltage_pu
        if v is None and values.get("voltage_pu") is not None:          # a guard named voltage_pu supplies the voted voltage when the caller gave none
            v = values["voltage_pu"]
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            if v is not None:
                reasons.append("voltage_reading_invalid")
        else:
            if v < self.v_safe_pu:
                self._v_collapse_since = t if self._v_collapse_since is None else self._v_collapse_since
                if t - self._v_collapse_since >= self.v_hold_s:
                    reasons.append(f"voltage_collapse:{v:.2f}pu"); worst = max(worst, Mode.SAFE)
            else:
                self._v_collapse_since = None
            if v < self.v_degraded_pu:
                self._v_low_since = t if self._v_low_since is None else self._v_low_since
                if t - self._v_low_since >= self.v_hold_s:
                    reasons.append(f"undervoltage:{v:.2f}pu"); worst = max(worst, Mode.DEGRADED)
            else:
                self._v_low_since = None
        # spoof
        self._spoofs = [x for x in self._spoofs if t - x <= self.spoof_window_s]
        if len(self._spoofs) >= self.spoof_limit:
            reasons.append(f"spoofing:{len(self._spoofs)}_refusals_in_{self.spoof_window_s:g}s"); worst = max(worst, Mode.SAFE)
        elif self._spoofs:
            worst = max(worst, Mode.DEGRADED)
        # state machine with hysteresis: escalate at once, relax only after recover_n clean steps
        events: list = []
        if worst >= self.mode:
            if worst > self.mode:
                events.append((t, "MODE", f"{self.mode.name}->{worst.name}"))
            self.mode = worst; self._clean = 0
            if worst == Mode.SAFE and latch_safe:
                self._latched = True
        else:
            self._clean += 1
            if self._clean >= self.recover_n and not self._latched:
                new = Mode(max(int(worst), int(self.mode) - 1))      # one level at a time
                events.append((t, "MODE", f"{self.mode.name}->{new.name}")); self.mode = new; self._clean = 0
        self.log.extend(events)
        return Decision(t, self.mode, values, reasons, self._allowed(link_up), self._policy(), events)

    def _allowed(self, link_up: bool) -> frozenset:
        if self.mode == Mode.NORMAL:
            return ALL_ACTIONS if link_up else ALL_ACTIONS - {"remote_dispatch", "market_orders"}
        if self.mode == Mode.DEGRADED:
            base = {"protection", "synthetic_inertia", "agc"}
            if link_up:
                base.add("remote_dispatch")
            return frozenset(base)
        return frozenset({"protection", "synthetic_inertia"})

    def _policy(self) -> str:
        return {Mode.NORMAL: "free", Mode.DEGRADED: "rate_limited", Mode.SAFE: "frozen"}[self.mode]

    # ---- command filter ----
    def filter_setpoints(self, requested: dict, current: dict | None = None) -> dict:
        """What the plant may actually be told to do. SAFE -> the frozen set; DEGRADED -> each change limited to ``max_step_frac`` of the current value; NORMAL -> as requested."""
        cur = dict(current if current is not None else self.last_setpoints)
        if self.mode == Mode.SAFE:
            return dict(cur)
        out = {}
        for k, want in requested.items():
            if not isinstance(want, (int, float)) or not math.isfinite(want):
                out[k] = cur.get(k, 0.0); continue                    # a non-finite order is never applied
            if self.mode == Mode.DEGRADED and k in cur:
                lim = max(abs(cur[k]) * self.max_step_frac, 1e-9)
                out[k] = cur[k] + max(-lim, min(lim, want - cur[k]))
            else:
                out[k] = float(want)
        return out


def apply_to_agent(agent, decision: Decision) -> None:
    """Map a decision onto an ``EdgeAgent``: DEGRADED/SAFE stop trusting remote orders (the agent then runs autonomously); SAFE also stops discretionary secondary control.
    UFLS and synthetic inertia are left exactly as they are: local protection is never switched off here."""
    if "remote_dispatch" not in decision.allowed:
        agent.comms_up = False
    agent.secondary = "agc" in decision.allowed
