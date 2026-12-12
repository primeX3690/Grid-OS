# GRID-OS — National Energy Operating System  (v0.8, eighth round)

A 5-layer, CPU-only, edge-native platform that treats electricity like internet traffic:
**digital twin → decentralized mesh ledger → energy-packet routing → AI coordination → national intelligence.**

```
L5  National Energy Intelligence   forecasting (HGB/XGBoost/Prophet/LSTM) · carbon · grid-code sandbox · real-data loaders
L4  AI Coordination Engine         synthetic inertia · black start · UFLS · AGC (ACE) · dispatch · autonomous edge agent
L3  Energy Packet Routing          Source|Dest|Quantity|Priority · loss/congestion-aware · AC/HVDC/50↔60 Hz
L2  Decentralized Mesh & Ledger    signed DAG · gossip · partition-heal · Byzantine quarantine · ML-KEM-768 + X25519
L1  Hardware Abstraction & Twin    multi-area swing dynamics · AC/DC power flow + N-1 · coupled co-simulation · MQTT/Modbus · UDP HIL
```

## Industrial pilot

Start a live or replay pilot on Windows with the [industrial pilot guide](docs/INDUSTRIAL_PILOT.md). The dashboard exposes the workflows licensed for Factory & Campus, Tier IV Data Center, Solar/Wind IPP, or Distribution Utility. The factory workspace runs a historical CSV or built-in sample and downloads HTML and PDF savings reports. The Python runtime and all pilot reports work without compiling Rust.

## Round 14: production hardening (r14) - see docs/ADR-0002_production_hardening.md and docs/PRODUCTION_GUIDE.md
Rust core (protocol framers, IEEE 738, sparse LU, edge store-and-forward, Ed25519 licence check) with Python fallbacks; five grid-loss engines; live/sim adapters with mTLS, dual-control actuation and a tamper-evident audit chain;
five licensed editions (`gridos license ...`, 403 `LicenseScopeError`, UI gating); US/EU/MENA/India region packs with dynamic 50/60 Hz; 100,000-bus AC solve; generic HIL, tag mapping, declarative grid codes, coupled
market clearing, PKCS#11/crypto-suite/residency layer; `gridos onboard --profile country.yaml`. Read section 3 of the ADR (corrections to the brief) and section 4 (not done) before quoting capabilities.

## Round 13: demo-ready (r13) — see README_DEMO.md, docs/ROBUSTNESS.md, docs/INTEGRATION.md, docs/REGION.md, docs/DATA_NEEDED.md, docs/AUDIT_R13.md
* **One-click offline demo** (`RUN_DEMO.bat` / `python -m gridos.demo`): 16 acts, self-contained HTML report, outbound connections blocked and counted (must be 0).
* **Synthetic demo data** (`data/demo/`, `gridos demo-data`): every loader reads it; all flagged SYNTHETIC; real files drop in with the same columns.
* **Region toggle** (`configs/region.yaml`, `gridos region`): USA / EU / INDIA / GCC / NEPAL / KSA select frequency, grid code and lazily imported feature modules.
* **Safe mode** (`l4_ai/safe_mode.py`, `gridos run safe-mode`): wrong data, cut link, voltage collapse, spoofed commands -> NORMAL / DEGRADED / SAFE; 31 tests, limits stated.
* **Service layer + dependency-free REST/SSE adapter** (`gridos/service.py`, `gridos/api/stdlib_server.py`, `examples/scada_client.py`); architecture rule enforced by a test.
* **Round 13b** (docs/NOTES_COVERAGE.md): every point of the regional note mapped to code; added multi-currency / time-of-use / tax billing, prepaid smart meters, 1000-shock Monte Carlo; **rail/metro sector removed**.
* **Audit**: `tools/tick_profile.py`, `tools/dead_code_audit.py`; 91 unused imports removed, one duplicated receiver buffer merged, state estimator 1.4-1.8x faster.

## Quick start
```bash
pip install -e ".[api,render,dev,pqc,ml]"
pytest -q                           # 654 test functions (LSTM, ns-3 and dashboard tests need torch / pip install ns3 / node+jsdom and skip otherwise; the GOAO C cross-check needs gcc)
gridos run all                      # every scenario, JSON summary
gridos run central                  # seventh round: central-core feeder-reconfig dc-availability pv-storm microgrid-islanding resync-pll p2p-trading fdi-attack live-replay video-v2-script (docs/CENTRAL_AND_VIDEO.md)
gridos video-v2 --out demo_v2.mp4   # the 8-act demo with RE + forecast, microgrid islanding, resync, P2P, cyber acts
gridos run field                    # sixth round: layer-bus did-zkp meter-tamper differential-grid billing-settlement phase-reactive preemptive-solar hydro-sinks ev-shaping der-gateway thermal-routing expansion-plan deployment-profiles (docs/FIELD_AND_GENERATION.md)
gridos run domains                  # fifth round: dc-pulse dc-firming edge-tsdb stream-transport dnp3 zero-trust ha-failover failure-prediction monitor-lookahead loss-detection (docs/DOMAINS.md)
gridos run spec                     # design-note layers: cascade-protection packet-spec border-gate hop-fallback fleet-update macro-routing solar-policy layer-links (docs/SPEC_TRACE.md)
gridos run adequacy | hvdc-dc | cascade | cascade-sweep | protection | cosim | voltage | hvdc | coupled | multi-area | powerflow | comms | scale | sandbox | network-down | mesh-partition
gridos acts                         # the 6-act video/dashboard script
gridos forecast                     # naive / HGB / XGBoost / Prophet per region
gridos render --seconds 120         # 2-minute 8-act video -> outputs/gridos_demo.mp4 (dashboard Demo mode follows it)
gridos serve --port 8080            # dashboard at http://localhost:8080/   (API docs at /docs)
python start_live_dashboard.py      # build ui/, serve locally at 127.0.0.1:8000, open /ui/
```
Optional Rust hot paths (`rust_core/`): `cd rust_core && maturin develop --release`; without the extension, all Python/SciPy paths remain available. `python tools/benchmark_rust_core.py` records measured timings (and only reports speedup when the extension is built). The interactive SLD is illustrative/read-only; breaker commands are not connected.

## V4.0 reference architecture (ninth round) — see docs/V4_ARCHITECTURE.md
Five layers as in the V4 diagram, each box traced to code and a test: IEC 104 + PAL + zonal twin (L1); fast DID path, slow DAG settlement, jurisdiction isolation, MQTT/TLS (L2); cells, contracts, HVDC under thermal limits (L3);
latency tiers, state estimation, AC-OPF (L4); CIM registry, consent exchange, advisory-only forecasts (L5). `gridos v4-demo` runs all five; `pytest tests/test_v4_*.py` checks them and the layer rules.

## Native ports and TypeScript dashboard (v0.8, eighth round) — see docs/NATIVE.md
| Layer | Language | Path | Checked against |
|---|---|---|---|
| L1/L4 edge hot path (GOAO receiver, triggers, relay zones, black-start model checker) | Rust | `native/gridos-edge` | Python reference, ~6 000 replayed steps/cases |
| L2 data plane (replay window, Merkle-batch Ed25519, tx checks) | Rust | `native/gridos-mesh` | Python, byte-identical sealed batches |
| Meter ingest (MTR1/GMAC, replay, tamper) | Go | `native/meter-gateway` | Python reference gateway, all 8 verdicts |
| Operator dashboard | TypeScript/React | `ui/` → `/ui` | real API responses (19 tests) |
| L3 market, L4 optimisation, L5 intelligence, twin | Python | `src/gridos` | unchanged |
`make native-test` runs everything; `python tools/native_conformance.py --check` proves the vectors are what Python produces today.

## Centralised core, resilience, video v2 (v0.8, seventh round) — see docs/CENTRAL_AND_VIDEO.md
| Item | Result (generated inputs, `gridos run central`) |
|---|---|
| Zero-field-install core | ingest gateway + meter VEE + gated balance; protection can be centralised on no link, AGC/feeder reconfiguration/capacitor banks/meter disconnect can (round trips fibre 40 ms ... 4G 1.2 s) |
| "15 % loss = theft" | at 10 MW / 11 kV the I^2R loss alone is 5 % (0.5 ohm) to 31 % (3 ohm) of the energy: the gap proves nothing without the line model |
| Feeder reconfiguration | remote tie switches: 9.3 % loss cut in the example; impossible if the tie is not remote-controlled |
| Data-centre uptime | N 4.2 nines, N+1 4.8, 2N 5.5 (five nines = 5.26 min/year); ride-through is UPS/STS hardware |
| Sandstorm solar drop | 91 % in 30 s (not ms): 1198 -> 25 MW/min with 70 MW / 8 MWh; 1 MWh storage fails |
| Microgrid / resync | planned islanding holds 50.0 Hz; unplanned nadir 48.6 Hz with UFLS; no storage collapses; resync closes at 2.96 s with 1.2 pu inrush vs 17 pu |
| FDI | gross false data removed; stealthy attack only caught by PMU cross-check; biased sensor shifts AGC (49.906 vs 49.964 Hz), median vote fixes it |
| Live replay | random theft/outages/duplicates/faults: >= 4 % theft found in 35/35 runs, 1-2 % not found, 0 false flags |

## Field losses and generation stages (v0.8, sixth round) — see docs/FIELD_AND_GENERATION.md
The V3.0 note was read claim by claim: implemented where it holds, corrected where the physics or engineering says otherwise, left out where it is not engineering. Measured results (generated inputs):
| Item | Result |
|---|---|
| Layer independence | the note's I/O matrix is enforced; with L2/L3/L5 stalled a fault still reaches the breaker command in ~1.2 ms (software path) |
| DID + zero-knowledge | Schnorr proof, 1-of-n anonymous membership, credentials with revocation; replay to another verifier rejected |
| Feeder/DT energy balance | I^2R subtracted first; 3.3 % theft on a feeder flagged and localised to the unmetered span, 1.5 kWh/15 min (0.6 %) is below what class 0.5/1.0 meters resolve |
| Meter tamper | cover/magnet/bypass events signed into the ledger; an insider edit is detected; supply cut only through the gated two-person path, never for protected consumers |
| Phase balancing | 24.2 % -> 3.9 % unbalance with three moves, but only for loads behind a phase selector; nothing moves without that hardware |
| Capacitor bank | pf 0.85 -> 0.97 (not 1.0), never leading, resonance warning |
| Pre-emptive solar | curtailment 1380 MWh with or without forecast: set by the thermal minimum load, not by foresight; foresight halves evening-ramp shortfall |
| Hydro pump mode | ~420 s (fixed speed), not milliseconds; the schedule starts early. Reactors are never commanded |
| EV shaping | 299.6 kW -> 150 kW at the transformer, nobody short; at 100 kW all 30 short by 454 kWh (reported) |
| Thermal routing | 220 kV circuit 618 MW cool, 294.5 MW at 48 C: 161.6 MW rerouted, 450 MW still delivered |

## Domains and data plane (v0.8, fifth round) — see docs/DOMAINS.md
AI data-centre use cases plus the seven-block architecture of the latest note, with the claims that did not survive measurement kept visible:
| Item | Result (assumed/generated inputs, `gridos run domains`) |
|---|---|
| The ₹80-120 cr/year gain-share figure | needs 762-1143 GWh/year saved; one 60 km line at 900 s headway saves ~2.2 GWh/year: **not supported without a bottom-up over many lines** |
| EU receptivity | timetable forecast cuts ramp violations 132 s -> 47 s when storage is marginal, no benefit over reactive when storage is adequate; unbalance 8.2 % -> 6.7 % (reduced, not zero) |
| GCC thermal limit | IEEE 738 dynamic rating: static 40 C rating overstates headroom in 7 of 24 hours of a 26-50 C day |
| AI pulse load | storage filter: oscillation band 20.1 -> 0.2 MW RMS, max ramp 2000 -> 1.6 MW/s; sized by the job-start step (60 MW saturates, 90 MW does not) |
| 99.99 % uptime | islanded solar+wind+4 h storage: 47 %; with grid tie + diesel: no unserved hour in the sample year |
| Edge filtering + tiered store | 266x reduction, 70/70 anomaly samples delivered raw; compaction keeps every point reachable |
| Transport | exactly-once TCP stream across reconnect, p50 0.015 ms loopback (not gRPC); MQTT-style broker with QoS 1 |
| DNP3 | CRC vector 0xEA82, select-before-operate, fuzzed, TCP loopback; no Secure Authentication, not conformance-tested |
| Zero-trust gate | forged / stale / replayed / out-of-role / revoked / rate-limited commands denied; two-person rule on breaker open; software HSM (no tamper resistance) |
| HA | lease + fencing: failover 2.0 s (3 s lease), slow-clock stale leader fenced, 0 alarms lost over a 60 s uplink outage |
| Failure prediction, loss detection | synthetic data only: thermal model + CUSUM; theft transformers 5/5 at 10 % per thief, 2/5 at 5 % (the limit) |

## Design-note layers (v0.8, fourth round) — see docs/SPEC_TRACE.md
The three-part design note (S_t / A_x / rerouting; the five layers' sub-logic; the inter-layer links) is mapped item by item to code and tests;
what already existed is marked as such and nothing is counted twice. Highlights, all measured (`gridos run spec`):
| Item | Result |
|---|---|
| Harmonic filter vs zero-crossing | 12/8/5/4 % harmonics + noise: **7 false RoCoF alarms** from the naive estimate, **0** from the filtered state vector |
| 30 s phase prediction | drifting angle: 0.31 deg RMS vs 4.5 deg for "no change"; oscillations and steps: **no skill** (falls back to the window mean) |
| VCPI | 0.998-0.9996 at the two-bus nose (pf 0.8 / 0.95 / 1.0); the L_mn index tried first only reached ~0.7, so it is not the trigger |
| Priority shed + islanding | protected classes (hospital, defence, data centre, heavy industry) untouched; low-power tier before disconnection; stressed sector isolated only if the remainder stays inside its reserve |
| Packet header / quantizer / PLL | 64-byte header, tamper-evident; energy conserved to 1e-10 kWh; PLL re-locks through 50 -> 49.7 Hz with no slip |
| Micro-fee clearing | 0.0001 % fee, Decimal, zero-sum per currency; only published pegs built in, floating FX must be supplied |
| Frequency-hopping fallback | 8/64 narrowband jam: 0.87 hopping vs 0.0 fixed; short dwell beats a follower jammer; fibre cut healed over radio edges (slot-level model, no RF) |
| Border consensus gate | both countries' signatures on one ledger record; meter disagreement closes the gate |
| P2P balancing | local push-relabel equals centralised max-flow on 40 random networks |
| Fleet updates | signed, anti-rollback, local safety envelope (a signed UFLS stage at 47 Hz is refused), canary rollout with auto-rollback |
| Policy sandbox | IEEE-118, 50 x 20 MW solar: 1 upgrade; 50 x 60 MW: 7; 50 x 120 MW: 72 + reverse flow (physical clear-sky solar curve) |
| 30 s predictor, hardened | oscillations now predicted by a matrix-pencil modal fit: 0.29 deg vs 1.5 deg for "no change"; steps re-converge within seconds (the step itself stays unpredictable) |
| Field I/O on real sockets | Modbus/TCP + SunSpec discovery, a PMU TCP session with fragmentation and corrupted frames (no wrong value accepted), GOOSE command path over UDP loopback: end-to-end p50 ~30 us, p99 ~0.1 ms on this host |
| Cross-border macro LP on published numbers | monsoon: Nepal exports 1,650 MW at midday, Bangladesh imports 2,560 MW, its unserved energy 25,888 -> 2,145 MWh; winter: Nepal imports at the evening peak |
| Data shipped | `data/snapshots/`: FX snapshot (5-7 Nov 2026, sourced, indicative) and a festival calendar 2026-27 (IN/NP/BD/AE/SA, each row tagged fixed / sourced / tentative with its source) |

## What running code proves (measured; every row has a test)
| Capability | Result |
|---|---|
| **Frozen cascade demo** (your grid + CSV) | Line A fails 1.8 s → Line B 140 % > 125 % (breaker timer) → GRID-OS acts at +0.3 s: no trip. Without it Line B trips at 2.3 s, north zone 278 MW blacks out. HVDC-assisted: 0 MW shed. Same status sequence as your CSV (7/7 rows) |
| **0.5 s co-simulation exchange** | 120 steps at 30 % loss + 20 % dup + 20 % reorder + 10 % corruption: all delivered exactly once, in order, worst latency 0.29 s; real UDP sockets verified; permanent loss surfaces as a reported gap, never silent desync |
| **Control path down** | edge guard: 0 trips; centralised-only: 1 trip, 278 MW lost |
| **Voltage / reactive** | heavy-load ramp: min V 0.72 pu (no control) → 0.90 pu with OLTC + switched shunts; AVR reactive-limit events reported; voltage-dependent loads |
| **HVDC controls** | weak-area nadir 48.84 Hz (const-P) → 48.97 (frequency support) → 48.96 with emergency power (120 MW), also across 50↔60 Hz; HVDC relieves a parallel AC line in the network solve |
| **Your area-level data** | derating is a 30 % *reduction* (x0.70) — consistent in every number of your file; **no line ever exceeds its derated limit** (worst 82 % at 2.5 s); the real issue is reserve: 50 MW at 2.0 s < one 140 MW unit. Unit loss then: no automation 48.93 Hz nadir + 354 MW blind UFLS; GRID-OS 49.63 Hz, 276 MW priority-ordered shed, first action at 1.72 s (before the unit trips) vs your CSV's 360 MW shed. Needs a fast fleet — see sensitivity in docs/CASCADE.md |
| **HVDC DC-line transients** | AC dip → Vdc 1.12 pu, no block; DC fault blocked in 0.2 ms, restart after 0.15 s; reversal smooth; **a DC fault at the frequency nadir deepens the weak-area dip 48.97 → 48.80 Hz** |
| **Real ns-3 in the loop** | ns-3 3.44 as the network model (point-to-point link, 30 % ns-3 packet loss): 25/25 steps exactly once in order, ns-3 propagation delay visible, retransmissions recovered; centralised cascade automation reacts in time at 0–10 % ns-3 loss but **misses the breaker at 30 % loss** (0.43 s vs 0.4 s) and when the link is down; the edge guard is unaffected |
| **External simulator process** | separate OS process speaking the GOCS frames over UDP through a 25 %-loss proxy: every 0.5 s step answered, overload command received and applied |
| **AVR excitation-limiter timing** | inverse-time OEL (1.5× Q for ~10 s): voltage held 0.96 vs 0.93 pu until the limiter acts at ≈10 s, then runback dip to 0.89 pu |
| **Generator protection** | under/over-frequency and voltage stages with delays; with the UFLS ladder first the island survives (nadir 48.4 Hz, no machine trips); without it both machines trip at 47.5 Hz and the island blacks out |
| **Assumption sensitivity** | Line B overloads after Line A fails only if its limit < 156 MVA (derate < 0.347 of nameplate) at 90 MW north-zone generation; < 197 MVA (0.439) at 40 MW. GRID-OS held in every tested combination |
| **v0.8 — guard, black start, zones** | guard worse than doing nothing in 1 of 144 contingency pairs (v0.7: 49), mean shed 96 MW (288), paid for with frequency margin (min nadir 49.0 Hz vs 49.44); handover-first removes the black-start capacity-band stranding; zone angles keep Kirchhoff around every zone loop (0.056 rad -> 6e-17) |
| **v0.8 — real-grid data** | 39-bus New England grid with N-1-sized 1200-1600 MVA ratings (secure market clears with 0 MW shed; v0.7's derived ratings shed 1775 MW); sourced India/Nepal/ENTSO-E/GCCIA anchors with provenance; distance-relay and OEL studies; risk score validated out of sample on 3 simulated years |
| **v0.8 — data path, N-2 AC, earth faults, bare metal** | loaders/validators for real unit/rating/relay/telemetry/LoA/EF/disturbance data (no real data shipped); AC N-2 (DC screen misses 3 voltage cases); ground-distance relays; UC at IEEE-118 scale by rolling horizon; analog-output driver, carbon-ledger API, multi-core runner, validated TOML config, HIL/cloud CI workflows (never run on hardware or a runner) |
| **v0.8 — comms, DC, market, PKI** | 50 ms exchange at 30 % loss: 100 % -> 1-2 % deadline misses; MTDC capacitor dynamics; unit commitment with ramps; X.509 certificates + pip-audit gate; Article 6.2 ledger; Opal-RT channel map |
| **v0.8.1 — mutual coupling, N-2 follow-up, GOAO receiver** | Zero-sequence mutual coupling of parallel lines (`earth_fault`, opt-in `z0m_ratio`): on a double circuit (Z0M = 1.5 Z1) a ground relay with k0 only mis-measures by up to 19 % (mean +2.2 %), with the parallel-line compensation by 0.09 %; with 0.3 |Z| fault resistance both are ~70 % off, so compensation does not fix resistive faults. Time-domain follow-up of the 3 AC N-2 voltage cases: pair (9,10) = voltage collapse, whole 39-bus system (5900 MW) at base load; (9,12) holds at base load and first loses load at 1.35 x load; (11,16) holds up to 1.40 x. GOAO receiver: Python twin + C99 header, identical outputs frame by frame on 400 random records (loss, corruption, duplicates, gaps, watchdog), hold and zero policy |
| **v0.7 — sparse power flow** | 9241-bus PEGASE case in 6 Newton iterations, ~0.4 s; max error vs pandapower 5e-11°; auto-selected from 400 buses |
| **v0.7 — cascades, market, HVDC, machines** | full cascade model (IEEE-118: 23/36 initiating events cascade, guard 1670 → 1167 MW mean loss, worse in 4); packet market with LMPs, congestion rent, N-1-secure dispatch (+8.5 %); multi-terminal/bipole HVDC; PSS turns −4.1 % damping into +17.8 %; UEL stops pole slipping but trips V/Hz later |
| **v0.7 — protocols** | GOOSE codec verified byte-exact against libiec61850 in both directions; real MMS round trip; IEEE 2030.5 control lifecycle; DLMS association with HLS5-GMAC; fuzzers found 3 real bugs |
| **v0.7 — formal check** | black-start guards model-checked (1750 states): a real v0.6 race found and fixed (model violations 47 → 0, <48.5 Hz excursions 12 → 0 on 60 random islands) |
| **v0.7 — scale & mesh** | 10^6 meter agents over worker processes, identical to single-process; L2 replay/pruning/snapshot/PKI/batching; k-zone coupling with 0.1 s exchange; dashboard v2 with WebSocket and roles |
| Synthetic inertia | 40 MW unit loss, 70% renewable island: nadir 48.26 → 48.89 Hz, RoCoF 5.28 → 2.71 Hz/s, UFLS stages 3 → 2 |
| Black start | dead 240 MW area restored in ~16 min, 49.15–50.49 Hz, critical loads first |
| Total network outage | Internet + mesh + GPS gone, generator trips: no blackout, nadir 48.89 Hz, back to 50.00 Hz on local control only |
| Cyber / EMP / partition | forged node out in 1 s, false-data node in 12 s, 0 honest nodes cut; split mesh re-converges to identical ledgers |
| **Multi-area dynamics** | demand surge in one zone: AC-tie swing shares inertia/governors — nadir 49.65 Hz vs 48.60 Hz with a frozen HVDC-style schedule; neighbour dips 49.68 Hz (it pays for the help) |
| **AGC / tie-line bias** | with AGC: f back to 49.999 Hz, tie flow back to schedule (59.7→59.9 MW); without: f stuck at 49.92 Hz, tie drifts 59.7→86.2 MW |
| **Power flow ↔ frequency twin** | IEEE-30 co-simulated with two frequency areas: tie flow (swing model) and network boundary flow (AC power flow) agree within 3 MW; losses, tie stiffness, protection trips and islanding feed back |
| **Cascade** | secure ratings: 0 trips, V≥0.98 pu. Tight ratings + surge: 11 line trips → islanding → one zone blacks out, 79 MW lost |
| Bus-level power flow | native AC Newton-Raphson matches pandapower on IEEE 14/30 (1e-15), 118 (3e-7 pu), 300 (5e-6 pu); DC, Q-limits, N-1, loadability |
| Scale | 5 M meters: 138 ms/step in one process, 0.08 ms per edge shard, 0.002 ms central merge, spoof recall 100% / 0 false alarms |
| **Meter comms** | HDLC-style frames + CRC-16/X-25: every single-bit corruption rejected; 99.3% reads succeed at 10% loss with retries; aggregate error at 20% lost reads 20.1% (counting zeros) vs 0.007% (baseline estimation) |
| PQC | liboqs ML-KEM-768 (real C library, built and executed here) hybridised with X25519; pure-Python ML-KEM fallback |
| Carbon | each routed packet's entry hash-chained and replicated on every gateway DAG ledger |
| Regulatory sandbox | one incident, five grid codes, live hot-switch; verdicts differ per code |
| Forecasting (synthetic) | IN: naive 2.92% · HGB 1.19% · XGBoost 1.20% · Prophet 4.94% MAPE |

## Honest scope notes (read before quoting numbers)
* **v0.8 seventh round**: not done on purpose: microsecond control from a server, "zero-touch" protection, five nines from software, the 49.63 / 48.93 Hz script numbers, the revenue / premium-fee / source-code-sovereignty statements, "100 % validated" (docs/CENTRAL_AND_VIDEO.md).
* **v0.8 sixth round**: not implemented on purpose: reactor control, zero-loss / zero-cyber-risk / zero-human-interference claims, microsecond actuation, exact theft coordinates, transformer-life 3x, the $3 B / World Bank / SaaS figures (docs/FIELD_AND_GENERATION.md lists each with its reason).
* **v0.8 fifth round**: every data-centre, meter and weather input is assumed or generated; storage engines are SQLite/gzip stand-ins; the HSM is software; DNP3 has no Secure Authentication; HA is lease + fencing on a simulated clock, not Raft. Full list: docs/DOMAINS.md "Not claimed".
* **v0.8.1**: the mutual coupling covers fully parallel circuits on the same bus pair (a partial parallel run is not modelled) and positive-sequence/zero-sequence only; the N-2 follow-up uses the quasi-steady cascade model (no load recovery or OLTC dynamics), and a diverged power flow counts as voltage collapse of the whole island; the GOAO receiver is a tested reference, **not** an RT-LAB/RSCAD model and not run on a card. Details in docs/V08.md.
* **v0.8**: see docs/V08.md and docs/DATA_V08.md. Ratings, unit dynamics and relay settings are the New England standard case plus published typical practice and stated assumptions, not any real utility's data; the Opal-RT map and the Article 6.2 ledger were not run against hardware or a registry; the guard saving costs frequency margin; demand shapes are synthetic anchored to published peaks.
* **v0.7**: see docs/V07.md for the limits of each item. Highlights: the combined risk score is a hypothesis (fits t = 2.5 s in sample, not out of sample); GRID-OS's preventive guard costs unserved load in 49 of 144 contingency pairs; the one-core sandbox could not measure multi-core speed-up; CI workflows (Sigstore, nightly fuzz) are written but not executed; latency numbers are software-only on loopback.
* **I misread your derating earlier.** `0.30` means a 30 % reduction (x0.70); my first demo used x0.30 (a 70 % reduction). At x0.70 the first grid does not cascade. The area-level data you sent later is the consistent one; the first demo stays as a harsher stress case (docs/CASCADE.md).
* **Your area-level data has no unit sizes, ramp rates, line impedances or the contingency.** I assumed 200 MW units (140 MW derated), 1 s turbine lag, x = 0.03 pu and loss of the largest unit in the central hub at 2 s (`grid_assumptions_v2.json`). The risk-score fit is a calibration on 7 points (corr 0.95), not a validation.
* **OMNeT++ was not run** (not installable here). ns-3 *was* run; anything that can send UDP can join through the frame contract (docs/COSIM.md).
* The dashboard JavaScript was executed in **jsdom** (live API, stubbed canvas): no errors, all panels populated, each act lights its own panel. Not run in a real browser; charts not inspected visually (the video frames were).
* HVDC DC-side model is RMS-level (no EMT/travelling waves/DC breakers/bipole asymmetry); restart inrush clamped at the converter rating; parameters illustrative.
* LSTM runs: IN 1.90 % MAPE (beats seasonal-naive 2.92 %, loses to HGB 1.17 %); EU 3.76 % (loses to naive 1.37 %). All demand data synthetic except what you supplied.
* Protection and OEL settings are illustrative defaults. A zone with no generation collapses at t=0 in the frequency model. Dense-Jacobian power flow (~500 buses). Cascades are protection-logic demonstrations, not predictions for a real grid.

## Regional plug-ins
See docs/REGIONAL.md. Run `gridos run regional`.
