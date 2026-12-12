## r15 - Rust NR/WLS, IEEE 2030.5 registration + FSA, ISO 15118 V2G
- Rust (`rust_core/src/nr_se.rs`, PyO3): sparse NR Jacobian J11/J12/J21/J22 assembled directly in CSR (`nr_jacobian_csr`), the whole NR inner loop (`nr_solve_polar`), WLS state estimation with sparse H and gain matrix (`wls_estimate`, `wls_jacobian_csr`). Python fallback automatic (`native_bridge.has`), `GRIDOS_DISABLE_NATIVE=1` forces it. Jacobians identical to the scipy assembly (diff 0.0), voltages agree to < 1e-9; WLS 1000 buses 0.07 s vs 52 s dense (same state to 5e-16), 20,000 buses in 1.5 s. Full NR on 100k buses is dominated by the LU and only ~5 % faster (see `tools/benchmark_nr_se.py`).
- `Estimator`: sparse Ybus always, dense matrices built lazily (Python path only), vectorised `h()`, bad-data step on sparse H in the Rust path; new `backend=` argument.
- `l1_twin/ieee2030_5.py`: schema layer (SCHEMA/validate/encode/decode, strict + GRID-OS profile), EndDevice registration with LFDI/SFDI/PIN check digits, Registration, FunctionSetAssignments, one DERProgram per primacy, ActiveDERControlList, DefaultDERControl, DERCapability, DER Response POST, EXI media-type negotiation (codec pluggable, none bundled). Documents are now emitted in XSD order (DERProgram, Time, DefaultDERControl, DERStatus fixed).
- `l1_twin/iso15118.py`: PhysicalValue, V2G_Message XML, V2GTP framing, ChargeParameterDiscovery/PowerDelivery/ChargingStatus/SessionStop, bidirectional (LP) planner, SECC and EVCC state machines, TCP transport. Fixed: invalid tariff selection left the charger in the wrong state.
- Tests: tests/test_rust_nr_se.py (14), 8 new in tests/test_ieee2030_5.py, 8 new in tests/test_v4_l1.py; the timing assertion in tests/test_l2_hardening.py is best-of-3. CI: new `rust-core` job in native.yml.

## Round 14 - production hardening (see docs/ADR-0002_production_hardening.md)
- Rust core: protocol framers, IEEE 738, sparse LU, edge ring + store-and-forward, Ed25519 licence verify; Python fallbacks for all.
- Five grid-loss engines (DLR, probabilistic forecast + BESS/H2 co-optimiser, DTR audit + tamper, C57.91 + DGA + RUL, VVO/CVR).
- Adapters (live/sim), edge resilience, mTLS, role/dual-control actuation guard, tamper-evident audit chain.
- Edition licensing (Ed25519), 403 LicenseScopeError, worker isolation, UI gating.
- Regional packs US/EU/MENA/IN; dynamic 50/60 Hz (`nominal`); 100k-bus solve; MC turbulence; generic HIL; tag-mapping; declarative grid codes; coupled market; crypto suites + PKCS#11 + residency; `gridos onboard`.
- Fixes: `tsdb` called a non-existent native name (`swing_door_trend`); `test_rust_accel` had the same typo.

# Changelog

## r14 (round 13b: notes coverage, railway removed)
- Removed: railway/metro sector (module `gridos.rail`, 4 scenarios, 3 region features, test file, doc rows). See docs/NOTES_COVERAGE.md.
- New: `l5_intel/tariffs` (multi-currency, time-of-use, tax stack, FX only from pegs/snapshots), `l5_intel/prepaid` (meter-side balance engine, STS-like tokens, safe-disconnect policy),
  scenarios `multi-tariff`, `prepaid-meter`, `mc-1000` (1000 random shocks x 4 cases); region presets carry currency + placeholder plan; master demo has 16 acts; tests/test_tariffs_prepaid_mc.py (20).
- Fixed on the way: Decimal NaN raised InvalidOperation instead of a refusal (found by the new tests).

## r13 (round 12: demo-ready)
- New: master demo (`gridos demo`, RUN_DEMO.bat, offline install scripts, README_DEMO.md); synthetic data set + loaders for transformer reports and curtailment days; region toggle (`configs/region.yaml`);
  safe-mode supervisor + closed-loop demo; service layer, stdlib REST/SSE adapter, SCADA example client; `tools/tick_profile.py`, `tools/dead_code_audit.py`, `tools/fix_unused_imports.py`.
- Tests: tests/test_robustness_safe_mode.py (31), tests/test_demo_data_region.py (12), tests/test_service_architecture.py (9).
- Changed: `DcEstimator.estimate` no longer builds a dense weight matrix (same results, faster); `ingest_gateway` accepts unit `pu`; `cosim` receivers share one `ReorderBuffer`.
- Removed: 91 unused imports, `powerflow._sbus`, `cerc_dsm._lin`, `cim._iso` (unreferenced).

## r12 (round 11)
- New: CERC DSM 2024 tables, multi-machine refinery model with ROCOF shedding and contingency table, site CSV loader, OCPP 2.0.1, ISO 15118 scheduling/sequence, IEC Annex E preset, sourced reference data (H2, DSM, wildfire, refinery practice), ignition-history loader, Arabic/French panel translations.
- `gridos run regional` now 15 scenarios; tests/test_regional2.py.
- Fixed: profile `duration` is exclusive (a profile ended one step late in OCPP 1.6J and 2.0.1).

## r11 (round 10: regional plug-ins)
- New: refinery islanding + fast load shedding, Monte Carlo disturbance harness, non-firm connection manager, DERMS/VPP, IEC 60076-7 transformer twin, desalination scheduler, AT&C + deviation settlement, wildfire PSPS, regional compliance checker, OCPP 1.6J, data-centre demand response, negative-price curtailment optimiser, dashboard i18n/RTL.
- `gridos run regional` (12 scenarios), docs/REGIONAL.md, tests/test_regional.py, ui i18n tests.
- Fixed during testing: VPP ignored forced EV charging on inject requests; V2G bound could loosen the departure floor.

## 0.8.0 — ninth round (V4.0 reference architecture implemented; same version number)

docs/V4_ARCHITECTURE.md has the box-by-box traceability (machine-checked) and the findings. New, each with tests:
- L1: IEC 60870-5-104 (codec, link, outstation, master, TCP), Protocol Adaptation Layer (one point map, four adapters, one command gate), zonal twin + DER request path.
- L2: dual-path trust (fast DID/HMAC session < 50 ms, slow DAG settlement in 1-5 s windows, never blocking control), multi-jurisdiction data isolation, MQTT over TLS (verified, mutual TLS, `require_tls`) tested against a real mosquitto.
- L3: cell partitioning, time-windowed router contracts, HVDC scheduling under every AC thermal limit (PTDF LP) refereed by AC power flow; HVAC ties refused as non-dispatchable.
- L4: latency tiers with enforced rules, WLS state estimation with bad-data processing, AC-OPF (matches MATPOWER case14 and pandapower).
- L5: CIM-style registry (EIC check characters), consent-based exchange, advisory-only forecasts gated by acknowledgement.
- `gridos v4-demo`; `tests/test_v4_architecture.py` (layer rules from the source); `ui/e2e/browser_check.py` (real-browser check, run in Firefox here); CI: browser job, mosquitto, rustfmt.
Found and fixed on the way: clippy lints in the Rust crates (CI would have failed), DC-vs-AC overload (117 %) in the first HVDC schedule, converter-loss sign on reversal, IEC 104 counter ordering with synchronous transports, MQTT without TLS.
Known and listed: AC-OPF takes 4.8 s at 118 buses (needs analytic derivatives), three pre-existing upward imports, CIM is not the full XSD, DNP3 analogue set-points absent.

## 0.8.0 — eighth round (native ports: Rust edge/mesh, Go meter gateway, TypeScript dashboard; same version number)

docs/NATIVE.md. Layer-appropriate languages, each conformance-tested against the Python module it ports (the Python stays the specification):
- `native/gridos-edge` (Rust, no dependencies): GOAO receiver + watchdog (+ `goao_rx` UDP binary), anomaly trigger, distance-relay zone decision, black-start model checker and trace grammar.
- `native/gridos-mesh` (Rust): replay window, Merkle-batched Ed25519 verification (sealed batches byte-identical to Python), tx id/signature check, admission pipeline.
- `native/meter-gateway` (Go, stdlib only): authenticated `MTR1` telemetry over UDP, DLMS TLV parse, HLS5 GMAC, replay window, tamper detectors, sharded workers, metrics, load generator.
- `ui/` (React + TypeScript): the operator dashboard, typed against the API, built to `src/gridos/api/static/app` and served at `/ui` (the single-file dashboard stays at `/`).
- `tools/native_conformance.py` (golden vectors), `tools/ui_fixtures.py` (real API responses for the UI tests), `tests/test_native_ui.py` (vectors/fixtures must equal a fresh Python run), `.github/workflows/native.yml`, `make native-test`, systemd units.
Findings kept in the docs: `serde_json` needs `float_roundtrip` or 1-ulp parse errors flip watchdog decisions in the conformance replay; Rust `verify_strict` and OpenSSL differ on adversarial Ed25519 encodings; the Rust edge paths run 30-100x faster than the Python reference on the same machine but no real-time bound was measured; `pqc.py`, the DAG graph logic and L3-L5 were deliberately not ported.

## 0.8.0 — seventh round (centralised core, rail/metro, data-centre availability, video v2; same version number)

docs/CENTRAL_AND_VIDEO.md; `gridos run central`; `gridos video-v2`. New modules, each with tests: `dataplane/ingest_gateway`, `l5_intel/ami_vee`, `l4_ai/control_envelope`, `l4_ai/feeder_reconfig`, `datacenter/availability`,
`l1_twin/resync` (SRF-PLL, sync-check, slip control), `l4_ai/microgrid`, `l4_ai/p2p_market`, `l5_intel/fdi`, `sim/live_replay`, `sim/acts_v2` + `sim/video_v2` (8-act demo: RE + forecast, islanding, resync, P2P, cyber), `sim/central_demos`; `profiles.py` gained the `central_core` profile.
Bugs found by tests and fixed: the P2P log took circulations out of a max-flow and misreported link use (now augmenting paths with net-flow capacity); the first PLL locked 90 degrees off the sine reference (now locks to its phase); the first resync closing window allowed a 10 degree / 0.1 Hz close that was marginal (now 5 degrees, 0.067 Hz).
Findings kept in the docs: a 15 % feeder gap can be entirely I^2R; protection cannot be centralised on any link; five nines needs 2N; the sandstorm drop is seconds, not milliseconds; the note's 49.63/48.93 Hz are not reproduced.

## 0.8.0 — sixth round (V3.0 note: layer independence, field losses, generation stages, regional cases; same version number)

docs/FIELD_AND_GENERATION.md (verdict per claim: implemented / existing / corrected / not done); `gridos run field`. New modules, each with tests:
- `interlayer/bus` (enforced input/output matrix, non-blocking layers, L1->L4 bypass timing), `l2_mesh/did_zkp` (DID, credentials, Schnorr and 1-of-n OR proofs), `l1_twin/smart_meter` + `l2_mesh/tamper_ledger` (tamper events, edit-evident storage, disconnect policy).
- `l5_intel/differential` (I^2R-aware feeder/DT balance, localisation to the unmetered span), `billing_anomaly`, `settlement` (verified shared savings, Decimal prosumer bills), `preemptive_dispatch` (rolling LP), `expansion` (two-node capacity LP).
- `l4_ai/phase_balance`, `reactive`, `surplus_sinks` (pump-mode state machine with real transition times, sink allocator, baseload plan), `ev_shaping` (signed tokens, least-laxity allocation).
- `l1_twin/der_gateway` (Volt-Var, frequency-watt, V2G, THD/IEEE 519), `generation_profiles`, `l3_packets/thermal_routing`, `profiles.py`.
Findings kept in the docs: solar curtailment is fixed by the thermal minimum load, a forecast does not reduce it; pump-mode change takes minutes; phase switching needs hardware at the transformer; a 40/500 MWh gap is not all theft; at a 100 kW limit coordinated EV charging cannot hide a shortfall.

## 0.8.0 — fifth round (railway, data centre, data plane; same version number)

Mapped in docs/DOMAINS.md; `gridos run domains`. New modules (each with tests; see the count in README):
- `rail/regen` (neutral-section bridge, station auxiliaries, wayside storage, capped export, exact energy balance; EU receptivity smoothing with a timetable forecast; unbalance proxy; gain-share arithmetic and the bottom-up sanity check), `l1_twin/dlr` (IEEE 738 steady-state and transient conductor model).
- `datacenter/pulse` (pulse-load generator, storage filter, GPU-side floor for comparison, spectral/ramp/frequency metrics, sizing, captive-renewable firming with availability measured by simulation).
- `dataplane/edge_filter`, `dataplane/tsdb` (hot SQLite / 1-minute rollups / cold gzip or Parquet, Influx and Timescale output), `dataplane/transport` (MQTT-style broker, exactly-once TCP stream).
- `l1_twin/dnp3` (link/transport/application subset, CROB select/operate, outstation, master, TCP server).
- `l2_mesh/hsm` (software HSM, PKCS#11 adapter), `l2_mesh/zerotrust` (command gate, gated sink).
- `ha/edge_node` (lease + fencing cluster, store-and-forward uplink, autonomous substation node).
- `l5_intel/failure_prediction`, `monitor`, `lookahead`, `loss_detection`.
- `sim/domain_demos` (13 scenarios), CLI `run domains`.
Docs: ARCHITECTURE layer table rewritten to the current tree; DOMAINS.md (trace, results, "Not claimed", verified-where matrix).
Bugs found by the new tests and fixed: the zero-trust gate never enforced its rate limit and crashed its decision logger on malformed input; the first rail comparison counted the storage's starting charge as a saving (now net of SoC change); the first DLR convection constants were IEEE 738-2006 mixed with 2012 and gave 20 kA (now 2012 constants, Drake-class ~1.0 kA at 40 C).
Measured findings kept in the docs: dense railway traffic gives ~0 % gain; the ₹80-120 cr bonus needs ~760-1140 GWh/year of saved energy; islanded renewables reach 47 % availability.

## 0.8.0 — fourth round (design-note implementation, same version number)

Mapped item by item in docs/SPEC_TRACE.md; `gridos run spec`. New modules (each with tests, 83 new test functions, 500 in total):
- L1/L3 state vector and triggers: `l1_twin/state_vector` (full-cycle DFT harmonic filter, Kalman 30 s tracker with oscillation guard), `l4_ai/anomaly_trigger` (RoCoF over 0.1 s, band with persistence, discriminant VCPI, predicted phase deviation), `l4_ai/priority_sched` (LP, graded low-power/disconnect tiers, protected classes), `l4_ai/islanding`, `l4_ai/rerouting`, `l4_ai/cascade_protection` (S_t -> A_x -> execution), `l4_ai/kinetic` (commands, interlocks, GOOSE sink).
- L1 packets: `l3_packets/header` (64-byte signed header), `quantizer` (energy quanta, software PLL, packet clock), `injection` (tagging, throttling), `clearing` (multi-currency, micro-fee, hash-chained journal); `l1_twin/pmu` (C37.118.2-style frames, SunSpec-style inverter driver).
- L2: `l2_mesh/fhss` (keyed hopping, jammer models, fibre-cut fallback), `l2_mesh/border` (cross-border gates, dual-signed records), `SecureChannel(cipher="aes256gcm")` (default unchanged).
- L4: `l4_ai/storage_alloc`, `renewable_coord`, `p2p` (push-relabel).
- L5: `forecast_ext` (festival calendar, weather -> PV/wind, 24 h / 7 d), `macro_alloc` (24 h LP), `policy_sim` (solar expansion on a bus-level case), `green_audit`, `fleet` (signed bundles, safety envelope, staged rollout).
- Part 3: `interlayer/` (L1->L2 pipeline, L2->L3 validator, L3->L4 interrupt, L4<->L5 polling and advisories).
- `planner.plan_packets_from_balances` (dict inputs; `plan_packets` unchanged in behaviour), `DynamicRerouter.blocked_router(derate=...)`.

Hardening round (same version): `state_vector.modal_predict` + step detector (oscillation and step regimes), `l1_twin/modbus_tcp` (Modbus/TCP server+client), `l1_twin/sunspec` (model discovery, model 1 + 123), PMU command frames and a TCP PMU server/client, `kinetic.measure_goose_loopback`, `forecast_ext` (Haurwitz/Spencer solar physics, `synthetic_weather`, `AdditiveForecaster`, region/confidence-aware festival CSV), `macro_alloc.south_asia_system` (asymmetric corridor limits, published anchors), `clearing.FxTable.from_snapshot` and `settlement_instructions_csv`, data files in `data/snapshots/`, scenarios `field-io` and `forecast-data`, `tests/test_spec_real.py` (21 tests; 521 in total). The earlier "limits" below were turned into work where engineering could remove them; what remains is in docs/SPEC_TRACE.md "Not claimed".

Measured limits recorded as tests (see docs/SPEC_TRACE.md "Not claimed"): the 30 s predictor is a trend extrapolator; the L_mn index does not reach 1 at the nose; zero-crossing frequency fails under inverter harmonics; software latencies are not relay latencies.

Verified in the build sandbox without pytest/hypothesis (no network): all 83 new tests and 172 existing test functions that do not need hypothesis/torch/fastapi, run through a small pytest stand-in; the full suite must still be run with real pytest (CI does).

## 0.8.0 — third round (maintenance, same version number)

New:
- `earth_fault`: zero-sequence mutual coupling of parallel lines (`z0m_ratio`, `compensate_mutual`, `add_parallel_circuit`, `mutual_coupling_study`); default off, output bit-identical to before when off (checked against the previous module). `gridos run earth-fault-mutual`.
- `sim/ne39_cascade.n2_voltage_followup`: event-driven follow-up of the three AC N-2 voltage cases (snapshot, loadability margin, cascade chain, first load multiplier that cascades). `gridos run n2-voltage-followup`.
- `l1_twin/goao_rx.py` (Python twin) and `tools/goao/goao_rx.h` (C99, no dependencies) + `goao_rx_demo.c` (POSIX UDP gateway) + `goao_rx_replay.c`: reference receiver for the GOAO analog-output frame, with a frame-by-frame cross-check test. docs/GOAO_RECEIVER.md.
- Tests: tests/test_earth_fault_mutual.py, test_n2_voltage_followup.py, test_goao_rx.py (417 test functions in total).

Fixed / housekeeping:
- README test count (132 -> 417 test functions), docs/ARCHITECTURE.md and docs/ROADMAP.md brought up to v0.8, CHANGELOG "Not done" contradiction, `.gitignore` now excludes `.hypothesis/`, `.pytest_cache/`, `dist/`, `out/` (the `.hypothesis/` directory is no longer shipped).


New (each item has tests; `gridos run v0.8`; details and limits in docs/V08.md, data provenance in docs/DATA_V08.md):
- Windowed selective-repeat ARQ (SACK, fast retransmit, adaptive RTO, bundling, loss-adaptive redundancy): 50 ms exchange at 30 % loss misses 1-2 % of deadlines instead of ~100 %.
- MTDC DC-capacitor/cable dynamics with droop/VDC controllers and DC over/under-voltage protection; machine saturation, TGOV1 governor and over-excitation limiter (I^2 t).
- Multi-period unit commitment with ramping, min up/down, reserve, N-1 rows, LMPs and uplift.
- Potential-based zone angles: Kirchhoff holds around every zone loop at all times (also with an open tie).
- Black-start handover-first policy (removes the capacity-band stranding); guard v0.8 (feeders, no N-1-1, batch restore): worse than doing nothing in 1 of 144 pairs instead of 49, at the cost of frequency margin.
- X.509 v3 certificates/CRLs (Ed25519), `pip-audit` gate on the project's 51 dependencies in CI (weekly and at release), X.509 fuzz target.
- 39-bus New England reference grid (34 lines + 12 transformers, 10 units, 6200 MW) with N-1-sized ratings, N-1/N-2, largest-unit-loss and governor/turbine-lag sweeps; distance relays (Z1 80 %/Z2 120 %, mho/quad, POTT), coordination and load-encroachment checks.
- Sourced facts with provenance (Grid-India, CERC/CEA/POSOCO, NEA, ENTSO-E, GCCIA), regional demand profiles, 3-year timeline with out-of-sample validation of the risk score.
- Opal-RT/RTDS 16-channel analog map; Article 6.2 ITMO/corresponding-adjustment ledger with BTR rows and reconciliation against the Gold Standard + Verra tool export.

Second round (same release):
- Benchmark parameter set applied: H/D/T'd0 per unit (23.3 s on the bus-39 equivalent), 50/60 Hz trip settings, double-peak demand anchor, +-10 V/16-bit OP5330/OP5340 profile with saturation tracking, 0.71/0.00 kg/kWh emission factors; the two mismatches with published facts are documented.
- Real-data path: loaders/validators/appliers for units, ratings, relay sheets, telemetry, Letters of Authorisation, emission factors and disturbance records (`gridos data-check`, templates); frequency-model fit and validation with identifiability; ENTSO-E reference-incident check. No real data is shipped.
- AC N-2 on the 39-bus grid (parallel), earth faults with residual compensation, rolling-horizon UC at IEEE-118 scale, cascade study on the 39-bus grid (derived ratings cascade in 48 of 56 events; the guard does not fix it).
- Analog-output driver (backends, watchdog, fixed-step loop), carbon-ledger API with reconciliation exports and an audit chain, multi-core `pmap` and shard runner, validated TOML configuration, `hil.yml`/`cloud.yml` workflows, systemd units, deploy script, compose.
- Fixed: `ci.yml` and `release.yml` from v0.7 were invalid YAML (unquoted colons in step names).
- Changed: ne39 inertia — a lost unit removes its own inertia (initial ROCOF -1.01 Hz/s instead of -0.87).

Changed:
- `AdequacyGuard` defaults to the v0.8 policy (`guard_policy='v07'` restores the old one); numbers quoted for the guard in the v0.7 README describe the v0.7 policy.
- Black-start orchestrator and model: `handover_first=True` by default.
- Zone graphs use zone angles by default (`meshed_angles=False` for the legacy behaviour).

Not done (see docs/V08.md): hardware runs, real utility/OEM/licensed data, registry connections. (UC at IEEE-118 scale is done in the second round as a rolling horizon; the full-horizon MILP is not solved in 900 s.)

## 0.7.0

New (each item has tests; numbers come from the tests/CLI, `gridos run v0.7`):
- Sparse Newton-Raphson AC power flow (CSR Ybus, analytic sparse Jacobian, SuperLU); auto-dispatch from 400 buses; PEGASE 1354/2869/9241 cases bundled; matches pandapower to 1e-9 pu; 9241 buses in ~0.4 s.
- Area-data sweeps (ramp rate, unit size, line impedance), full contingency sweep (every unit x area x time + whole-area loss), combined risk score **hypothesis** with leave-one-out and permutation evidence.
- Multi-terminal HVDC (DC network solve, droop sharing, saturation, islanding) and bipole links (pole outage, overload window, ground current).
- Excitation: PSS, under-excitation limiter on an SMIB machine; protection: loss-of-synchronism (R-X blinders) and volts-per-hertz.
- Full cascading model (islanding, governors/UFLS, thermal line trips, under-voltage generator trips, cause chains, optional GRID-OS guard).
- Packet market: DC-OPF LMPs from LP duals, congestion rent, settlement identity, N-1-secure dispatch (LODF constraint generation), transfer capability and priced transfers.
- Correlated feeder-level comms loss estimators; DLMS/COSEM association layer model (LLS, HLS5-GMAC, access rights, replay); re-association storm model.
- 10^6 meter agents across worker processes with lossy/correlated comms (exactly equal to the single-process reference).
- L2 mesh: replay window + equivocation evidence, DAG pruning + quorum-signed snapshots, PKI (root -> issuing CA -> node, CRL, rollover), Merkle signature batching.
- IEC 61850 GOOSE codec + publisher/subscriber (verified both directions against libiec61850), real MMS adapter over libiec61850, IEEE 2030.5 DER server/client/adapter, software latency budget.
- Dashboard v2: login/roles, scenario builder, WebSocket live streaming with operator event injection (jsdom end-to-end test).
- Coupled model on a general zone graph (k zones) with sub-second exchange; pipelined reliable exchange.
- Black-start as an explicit transition system with exhaustive model checking and property tests.
- Fuzz harness (black-box + atheris), CycloneDX SBOM, reproducible builds, signed release manifest, CI workflows (ci / fuzz / release with Sigstore + provenance).

Fixed (found by the new tests/fuzzers):
- v0.6 black-start could pick up load while the battery was leaving grid-forming mode (model-checking counterexample; 12 of 60 random islands dipped below 48.5 Hz). `freeze_pickup_in_handover=True` is now the default.
- v0.6 `decode_read_response` raised `struct.error` on a CRC-valid short frame.
- DLMS meter model: empty SAP field and short system title crashed the handler (found by atheris).
- `ReliableChannel.send` serialised steps on acknowledgements; added `wait_ack=False` pipelining and `flush()`.

Changed: `ac_power_flow(method="auto")`; `DagLedger` options (replay_window, max_skew_s, orphan_cap); `MeshNetwork(use_seq, trust_store, ledger_kwargs)`; `CoupledSimulation` returns `pf_boundary_flows`.
