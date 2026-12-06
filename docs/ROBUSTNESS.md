# Robustness: what the software does when data, links or commands go wrong (round 13)

Module `gridos/l4_ai/safe_mode.py`; closed-loop demo `gridos run safe-mode`; 31 tests in `tests/test_robustness_safe_mode.py`.

## The answer to "three sensors send wrong data, or the network is cut, or someone spoofs commands"
`SensorGuard` checks every reading (finite number, physical range, fresh, not changing faster than physics allows), then takes the **median of the survivors**; with three or more sensors an
outlier against the vote is rejected. `SafeModeSupervisor` turns all findings, the link state, voltage and spoof reports into a mode:

| Mode | When | Allowed |
|---|---|---|
| NORMAL | all inputs trusted | everything |
| DEGRADED | a sensor rejected, last value held, link down > timeout, voltage < 0.90 pu, a refused command | protection, AGC on the voted value, remote orders only if the link is up, setpoint changes limited to 5 % per step |
| SAFE | no trusted frequency after the hold time, vote disagrees with the independent reference, voltage < 0.70 pu, >= 3 refused commands in 10 s | protection only (UFLS, synthetic inertia). Setpoints frozen, remote/market/discretionary orders refused, alarm |

Escalation is immediate; relaxing needs `recover_n` clean steps and goes one level at a time (no flapping). Protection is never switched off by this module.

## Measured behaviour (tests, not claims)
* NaN / inf / strings / None / booleans / wrong containers: rejected or degraded, never an exception (3000-step random-garbage test).
* One liar of three outvoted; three of five with different lies outvoted; **three of three dead (NaN) -> hold 2 s -> SAFE**.
* Link cut: DEGRADED after the timeout, remote orders refused, protection kept; back to NORMAL after the clean stretch.
* Forged, replayed and stale commands are refused by the zero-trust gate (existing) and counted; 3 in 10 s -> SAFE; the gate's hash-chained log stays verifiable.
* Closed loop on the swing-equation island (link cut, unit trip, all sensors dead, forged commands, voltage collapse): no blackout, UFLS stays armed, forged commands accepted 0/3.
* False-data injection on the 39-bus estimator: three simultaneous gross errors found and removed.
* PMU time alignment buffers out-of-order C37.118 frames to a bounded jitter window and interpolates only bracketed values; overflow/late/drop counters are exposed rather than hidden.
* The edge HA model requires an unexpired quorum lease and its current fencing epoch at actuation admission, not only a locally believed lease. This model does not replace a replicated consensus service or hardware interlocks.
* `l5_intel.alarm_manager` supports shelving, chattering suppression and suppression of downstream low-voltage annunciations when a topologically upstream breaker-trip alarm is active.

## Limits stated by the tests
* **Sensors that lie together and consistently cannot be detected by software alone** (`test_limit_sensors_lying_together...`). An independent reference (physics prediction, a PMU on another
  network, backup dataset) catches it (`test_same_attack_is_caught_with_an_independent_reference`). The residual test of a state estimator is blind to a stealthy attack by construction; the PMU cross-check sees it.
* Thresholds are defaults (40-70 Hz range, 10 Hz/s rate, 2 s stale, 0.90/0.70 pu) to be set from the site's grid code and sensor datasheets.
* This is a supervisory layer in software, not a certified safety function (IEC 61508/SIL) and not a replacement for relay hardware.
* Swinging Door Trending with zero tolerance preserves all raw points; positive tolerances are lossy and only suitable for a historian policy that explicitly accepts the configured bounded error.
* The UI single-line diagram is illustrative and read-only; it is not connected to field telemetry or breaker actuation.
