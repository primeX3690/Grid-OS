# Domains and data plane (v0.8, fifth round)

Maps the three-part note of this round (AI data-centre use cases, the seven-block architecture, the docs corrections) to code, tests and measured results.
**NEW** = written this round, **EXISTING** = was already in the project (listed so nothing is counted twice).
Run everything: `gridos run domains` (10 scenarios) or one of `dc-pulse dc-firming edge-tsdb stream-transport dnp3 zero-trust ha-failover failure-prediction monitor-lookahead loss-detection`.
Tests: `test_datacenter.py`, `test_dataplane.py`, `test_dnp3.py`, `test_zerotrust_ha.py`, `test_l5_domain.py`, `test_domain_scenarios.py`.
All inputs below are **assumed or generated** (GPU load shape, weather, meters, tariff); nothing here is a measurement from a data centre or utility.

## Part 1 — documentation corrections
| Item | Done |
|---|---|
| ARCHITECTURE layer table was stale (v0.1–0.3 modules) | Rewritten: every package and module in the tree, grouped by function, plus a fifth-round data-flow section |
| "Verified in software only" was scattered | The matrix at the end of this file lists, per area, what is verified here and what closes the gap |
| SPEC_TRACE had no "Not claimed" for new work | "Not claimed" at the end of this file; SPEC_TRACE remains the trace of the earlier note |
| DATA_V08 tags (published / derived / synthetic) | Unchanged; the new generators are tagged **synthetic** below |

## Part 2 — use cases
### AI data centre (`datacenter/pulse.py`)
| Item | Status | What the tests establish |
|---|---|---|
| Pulse load balancing in milliseconds (L3/L4) | NEW | 10 ms model of a synchronised job (100/55 MW, 1.5 s, assumed). A storage filter (90 MW / 2 MWh) cuts oscillation-band RMS from 20.1 MW to 0.2 MW and the maximum ramp from 2000 to 1.6 MW/s, no saturation, SoC 0.32–0.50. 60 MW saturates for 4.9 s at job start: the start step is what sets the power rating (sizing function: 80 MW, 0.9 MWh) |
| Versus GPU-side power smoothing | NEW | A floor at 85 % of peak removes the dips but wastes 0.6 MWh in 240 s and leaves 6.9 MW RMS in the band; storage wastes nothing beyond conversion loss |
| Grid effect | NEW | On a 5 GW island (H = 4 s, droop 5 %, illustrative) the job stop gives RoCoF 0.0997 Hz/s raw and 0.0054 Hz/s smoothed |
| Captive renewable integration, 99.99 % uptime | NEW, **qualified** | `firming_year` (generated weather, hourly, one year, 100 MW load). Islanded 250 MW solar + 80 MW wind + 4 h storage: **47 %** available. Oversized (400/150 MW, 8 h): 74 %. Grid tie 100 MW: 99.89 %. Grid tie + diesel: no unserved hour in the sample year (≥ 99.99 %). Packet routing does not create energy: four nines needs a firm source |

## Part 3 — the seven-block architecture
| Block | Status | Module | What the tests establish |
|---|---|---|---|
| 1 Data flow: edge sensors → MQTT/gRPC-style transport | NEW + EXISTING | `dataplane/transport`; EXISTING `l1_twin/pmu`, `telemetry` (paho MQTT, Modbus) | MQTT semantics in process (`+`/`#`, retained, QoS 1 redelivery). TCP stream with length prefix, CRC, cumulative acks: exactly-once across a dropped connection, p50 0.015 ms / p99 0.04 ms on loopback, ≈ 700 k samples/s on this host. **Not gRPC** (grpcio absent) |
| 2 Simulation: digital twin, 10 min–1 h look-ahead | NEW + EXISTING | `l5_intel/lookahead` on EXISTING `powerflow`, `ne39` | Forecast load trajectory → AC solve per step; on the 39-bus case the first voltage violation appears at the 50-minute step and the first overload at 60 for the assumed +10 %/10 min ramp; ≈ 100 AC solves/s on this host (measured, not asserted) |
| 2 Failure prediction (transformer/line) | NEW | `l5_intel/failure_prediction` | IEEE C57.91-form thermal model (steady state equals the rated rises, ageing factor 1 at 110 °C); time-to-limit under a load forecast; CUSUM cooling-fault detector finds a +9 °C bias in minutes and does not false-alarm on noise; line conductor transient from `dlr`; ranked risk list. Parameters typical, series synthetic |
| 3 Control: IEC 61850 / DNP3 to breakers | NEW (DNP3) + EXISTING | `l1_twin/dnp3`; EXISTING `iec61850`, `l4_ai/kinetic` | DNP3 subset: block CRCs (catalogue vector 0xEA82), transport segmentation, class 0 poll, CROB select/operate/direct operate with timeout and single-use select, 3000+3000 random/mutated inputs never crash it, TCP loopback. **No Secure Authentication, no unsolicited responses, no third-party conformance run** |
| 4 Zero trust: HSM, signed commands | NEW + EXISTING | `l2_mesh/hsm`, `l2_mesh/zerotrust`; EXISTING `pki`, `x509pki`, `pqc` | Non-exportable keys by API, PIN lock-out, hash-chained audit. Command gate: forged, stale, replayed, out-of-role, over-limit, revoked, rate-limited and malformed commands denied; two-person rule for breaker opening; decision log tamper-evident. **Software HSM: same semantics, no tamper resistance.** The PKCS#11 adapter was not run against a token. Two bugs found by the tests while writing this (rate limit was never enforced; malformed input crashed the logger) are fixed |
| 5 High availability: local node, autonomous | NEW | `ha/edge_node` | Lease + fencing token over a majority of coordination replicas: one leader, failover in 2.0 s with a 3 s lease, a minority partition cannot acquire, a deposed leader with a slow clock is fenced (9 commands rejected), applied tokens never decrease. Node runs its control step with the uplink down; 60 s autonomous, 5 alarms delivered after reconnect, 0 lost; telemetry is dropped before alarms. **Not Raft; simulated clock; not run across real hosts** |
| 6 Time-series storage | NEW | `dataplane/tsdb` | SQLite hot tier, 1-minute rollups, gzip (Parquet when pyarrow is present) cold files by day; compaction verifies the cold file before deleting hot rows; every point stays reachable; Influx line protocol and Timescale DDL emitted. **Stand-ins for InfluxDB/TimescaleDB/S3, not those engines** |
| 7 Tiered storage + edge filtering | NEW | `dataplane/edge_filter`, `tsdb` | 72 000 samples → 271 items (266×); all 70 injected anomaly samples delivered raw with lead-in and tail; summaries conserve sample counts |
| Real-time monitoring, alarm handling | NEW | `l5_intel/monitor` | 20 000 points: ≈ 2.9 M updates/s in process, staleness and roll-up by substation/region/national, ISA-18.2-style alarm states, flood collapse (12 alarms shown as 6 incl. one parent) |

## What is verified where
| Area | Verified in this repository | Needs (to close the gap) |
|---|---|---|
| Data-centre smoothing | assumed load shape, 10 ms | a measured power trace from a training cluster, the converter's own loop |
| Protocol codecs (DNP3, GOOSE, Modbus, PMU) | frame layouts, round trips, fuzz, loopback sockets | a conformance run against an independent stack and real devices |
| HSM / zero trust | software semantics, tamper-evident logs | a PKCS#11 token, key ceremony, certificate lifecycle |
| HA | lease + fencing logic on a simulated clock | multi-host test with real network faults |
| Storage engines | SQLite/gzip stand-ins | InfluxDB/TimescaleDB and an object store at the target ingest rate |
| Failure prediction, theft detection | synthetic series | utility data for fitting and for measuring precision/recall |
| Hardware (sensors, PMUs, inverters, switchgear) | none | the real devices |
| CI workflows | defined, never run in this sandbox | a push to a CI service |

## Not claimed
99.99 % from renewables alone; gRPC; InfluxDB/TimescaleDB; a hardware HSM; DNP3 conformance or Secure Authentication; Raft; any figure about a real data centre or utility.
