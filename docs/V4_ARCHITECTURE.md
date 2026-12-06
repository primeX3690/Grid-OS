# GRID-OS V4.0 — implementation of the reference architecture (ninth round)

```
GRID-OS V4.0: GLOBAL, CROSS-BORDER & RENEWABLE ENERGY OS (ENGINEERING-GRADE REFERENCE ARCHITECTURE)
LAYER 5  National & cross-border intelligence (exchange, not control): CIM 62325 registry + consent APIs | advisory RE/demand forecasting, no auto-dispatch | settlement, NTL, carbon
LAYER 4  Latency-tiered AI coordination: FAST 1-10 ms edge reflex only | OPERATIONAL 100 ms-2 s state estimation, AC-OPF, BESS sync | PLANNING min-hrs forecasting, storage, dispatch
LAYER 3  Cellular energy routing: cell partitioning | router contracts + HVDC/HVAC interconnector control | thermal-limit-aware flow, VAR regulation
LAYER 2  Dual-path trust & settlement (off the control path): FAST <50 ms DID + lightweight credentials | SLOW 1-5 s DAG ledger | IEC 61850 + MQTT/TLS + multi-jurisdiction isolation
LAYER 1  Device-native abstraction & zonal twin: Modbus/DNP3/IEC 61850/IEC 104 -> canonical | Protocol Adaptation Layer | substation/feeder twin + bidirectional DER gateway
```

Rule of this round: every box is either **implemented here and tested**, **already present and re-used (with the existing test)**, or **listed as not done**. The table is machine-checked
(`tests/test_v4_architecture.py`: every path below must exist), and the layer rules are checked from the source, not from this prose.

## Traceability: box -> code -> test -> status
| Layer / box | Code | Test | Status |
|---|---|---|---|
| L1 IEC 60870-5-104 | `src/gridos/l1_twin/iec104.py` | `tests/test_v4_l1.py` | **new**: APCI/ASDU codec (12 types, CP56Time2a), link state machine (k/w windows, N(S)/N(R)), outstation (interrogation, select-before-execute, deadband), master, TCP; byte-exact standard frames; fuzzed |
| L1 Modbus / DNP3 / IEC 61850 | `src/gridos/l1_twin/modbus_tcp.py`, `src/gridos/l1_twin/dnp3.py`, `src/gridos/l1_twin/iec61850.py` | `tests/test_dnp3.py`, `tests/test_iec61850.py` | existing |
| L1 Protocol Adaptation Layer ("write once") | `src/gridos/l1_twin/pal.py` | `tests/test_v4_l1.py` | **new**: one point map, 4 adapters; the same physical state over Modbus (real socket), DNP3, GOOSE and IEC 104 yields identical canonical samples; one `CommandGate` for all protocols |
| L1 Substation / feeder twin | `src/gridos/l1_twin/zone_twin.py` | `tests/test_v4_l1.py` | **new**: feeder aggregates, staleness, substation balance check that flags a lying feeder meter |
| L1 Bidirectional DER gateway | `src/gridos/l1_twin/der_gateway.py`, `src/gridos/l1_twin/zone_twin.py` | `tests/test_v4_l1.py` | existing rules (volt-var, S limit) + **new** upper-layer request path through the gate |
| L1/L4 fast loop in production language | `native/gridos-edge/src/goao.rs`, `native/gridos-edge/src/trigger.rs`, `native/gridos-edge/src/relay.rs` | `native/gridos-edge/tests/conformance.rs` | eighth round (Rust, conformance with Python) |
| L2 FAST path (DID + lightweight credentials, < 50 ms) | `src/gridos/l2_mesh/dualpath.py`, `src/gridos/l2_mesh/did_zkp.py` | `tests/test_v4_l2.py` | **new**: signed X25519 handshake once, HMAC per message, replay window, scopes, revocation; handshake ~1.3 ms, p99 per message ~0.04 ms here |
| L2 SLOW path (DAG settlement, 1-5 s) | `src/gridos/l2_mesh/dualpath.py`, `src/gridos/l2_mesh/dag.py` | `tests/test_v4_l2.py` | **new**: bounded non-blocking queue, window must be 1-5 s, Merkle-batched sealing (one signature check per window); a blocked ledger does not delay control decisions (tested) |
| L2 IEC 61850 GOOSE/MMS | `src/gridos/l1_twin/iec61850.py` | `tests/test_iec61850.py` | existing |
| L2 MQTT over TLS | `src/gridos/l1_twin/telemetry.py`, `src/gridos/dataplane/transport.py` | `tests/test_v4_mqtt_tls.py` | **new**: TLS (>= 1.2, CA pin, host-name check, optional mutual TLS) and `require_tls`; tested against a real mosquitto broker. The in-process broker in `transport.py` has MQTT semantics, no TLS |
| L2 Multi-jurisdiction data isolation | `src/gridos/l2_mesh/jurisdiction.py` | `tests/test_v4_l2.py` | **new**: per-jurisdiction keys (HKDF), AEAD bound to jurisdiction/classification, deny-by-default transfers under bilateral rules, k-anonymity aggregate / anonymise only, hash-chained audit |
| L3 Cell partitioning | `src/gridos/l3_packets/cells.py` | `tests/test_v4_l3.py` | **new** (on `partition_zones`): cells, tie branches, net positions |
| L3 Router contracts + HVDC/HVAC control | `src/gridos/l3_packets/cells.py`, `src/gridos/l3_packets/router.py`, `src/gridos/l1_twin/hvdc_multi.py` | `tests/test_v4_l3.py`, `tests/test_hvdc_multi.py` | **new**: time-windowed MW contracts; HVDC set-points by LP over PTDFs under every AC branch limit; HVAC ties are refused as dispatchable; AC power flow referees the DC answer and tightens until within limits |
| L3 Thermal-limit-aware flow | `src/gridos/l3_packets/thermal_routing.py` | `tests/test_v4_l3.py` | existing router capacity from dynamic ratings + new branch-limit constraints in the schedule |
| L3 VAR regulation | `src/gridos/l4_ai/reactive.py` | `tests/test_v4_l3.py` | existing (not re-implemented) |
| L4 FAST tier (1-10 ms, reflex only) | `src/gridos/l4_ai/tiers.py`, `native/gridos-edge/src/blackstart.rs` | `tests/test_v4_l4.py` | **new** rule set + reference runtime; production implementation is the Rust crate |
| L4 OPERATIONAL: state estimation | `src/gridos/l4_ai/state_estimation.py` | `tests/test_v4_l4.py` | **new**: WLS, analytic Jacobian, chi-square test, largest-normalised-residual identification, observability check; IEEE-14 ~5 ms, IEEE-118 ~0.19 s |
| L4 OPERATIONAL: AC-OPF | `src/gridos/l4_ai/acopf.py` | `tests/test_v4_l4.py` | **new**: matches MATPOWER case14 optimum (8081.52 vs 8081.53) and pandapower's OPF; re-verified by Newton-Raphson. IEEE-14 ~0.03-0.16 s, IEEE-30 ~0.08 s, **IEEE-118 ~4.8 s (over the 2 s budget)** |
| L4 OPERATIONAL: BESS sync | `src/gridos/l4_ai/storage_alloc.py` | `tests/test_v4_l4.py` | existing allocation; tier registration checks purpose `BESS_SYNC` |
| L4 PLANNING tier + deadline discipline | `src/gridos/l4_ai/tiers.py` | `tests/test_v4_l4.py` | **new**: late output discarded, a stalled planner cannot delay the reflex loop (p99 < 10 ms with a planner blocked for seconds) |
| L5 CIM registry | `src/gridos/l5_intel/cim.py` | `tests/test_v4_l5.py` | **new, CIM-style** (not the full IEC 62325-451 XSD): EIC check characters verified on 11 published codes, period/resolution/point validation, signed versioned hash-chained registry |
| L5 Consent-based APIs | `src/gridos/l5_intel/consent.py` | `tests/test_v4_l5.py` | **new**: owner-signed, purpose/type/domain/time-scoped, revocable, field projection, tamper-evident audit |
| L5 Advisory forecasting, no auto-dispatch | `src/gridos/l5_intel/advisory.py`, `src/gridos/l5_intel/forecast.py` | `tests/test_v4_l5.py`, `tests/test_forecast_models.py` | **new** gate (signed advisory -> acknowledged by L4/operator -> bounded planning targets only) over existing models |
| L5 Settlement, NTL, carbon | `src/gridos/l5_intel/settlement.py`, `src/gridos/l5_intel/loss_detection.py`, `src/gridos/l5_intel/carbon.py`, `src/gridos/l3_packets/article6.py` | `tests/test_article6.py`, `tests/test_meter_losses_phase.py` | existing |
| Whole stack in one run | `src/gridos/v4_demo.py` (`gridos v4-demo`) | `tests/test_v4_architecture.py` | **new** end-to-end run with per-layer contracts asserted |
| Layer rules | — | `tests/test_v4_architecture.py` | **new**: no new upward imports; L5 reaches L4 only through listed modules; tier and dual-path constants equal the architecture's numbers |

## What the checks found (not hidden)
* **Three upward imports already existed** (a lower layer importing a higher one): `l1_twin/ne39.py -> l3_packets`, `l1_twin/zonegraph.py -> l4_ai`, `l3_packets/injection.py -> l5_intel`. They are listed in the test as
  known debt; the test fails if a fourth appears and passes if one is removed.
* **MQTT had no TLS** (the architecture says MQTT/TLS). Added with verification on; before this round a field deployment would have been plaintext.
* **DC planning vs AC reality**: the first HVDC schedule respected every DC limit and still loaded one line to 117 % in the AC power flow (reactive power). The AC referee now tightens the offending branches
  (3 refinements on IEEE-30) and the delivered schedule is within 0.1 % of the limit. Planning with DC alone would have been wrong.
* **Converter losses need two variables**: a single signed set-point charged the loss on the wrong end when the flow reversed; found by a test with equal prices, fixed by separate forward/reverse transfers.
* **A link bug found by the tests**: with a synchronous transport the peer's reply arrived before the sender had advanced its send counter; state is now updated before transmitting.
* **AC-OPF is too slow at 118 buses** (4.8 s with SLSQP and finite-difference Jacobians vs the 2 s operational budget). Correct at every size tested; a national model needs analytic derivatives / an interior-point solver (IPOPT/PIPS).
* **A numerical-sensitivity finding in the existing voltage scenario**: the over-excitation limiter's activation time moved by one 1 s sample (t = 11 -> 10 s, final voltage 0.908 -> 0.888 pu) after a NumPy/SciPy change in the environment, with identical code and seed. The limiter acts when an inverse-time integral crosses a threshold, so the result is only as stable as that crossing; the UI contract test therefore checks the *shape* of this response, not its values, and any claim about "OEL acts at t = N s" should carry a ±1 s caveat.
* **DNP3 analogue set-points** are not implemented in the existing DNP3 subset (CROB only), so the PAL refuses analogue commands over DNP3 rather than faking them.

## Honest limits of this round
* CIM: document model and registry, **not** a validated IEC 62325-451 / ENTSO-E XSD implementation. Building the conformant exporter is the next step (needs the schemas and a validator).
* The PAL adapters work on decoded protocol structures; connection management (reconnect, polling schedules, secure sessions per protocol) is the gateway's job and is not here. IEC 104 has no TLS (IEC 62351-3) yet.
* The reference tier runtime is Python threads: it demonstrates and enforces the rules; hard real-time belongs to the Rust crate on a PREEMPT_RT host (still unmeasured, see `docs/NATIVE.md`).
* Jurisdiction control is a technical control set; which law governs which record is a compliance input (the rule table), not something this code can decide.
* Router contracts here are MW caps with a price; there is no market clearing or settlement-rule engine behind them in this round (settlement of delivered energy is the existing `settlement.py`).
* Everything ran on synthetic and published test cases (IEEE-14/30/118, MATPOWER case14 data); no utility data, no hardware.

## Run it
```bash
gridos v4-demo                       # one pass through all five layers, JSON out
python -m pytest tests/test_v4_*.py -q
```
