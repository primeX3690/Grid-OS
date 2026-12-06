# Roadmap

## Done in v0.2 (from the v0.1 gap list)
Scale proof · bus-level AC/DC power flow + N-1 + loadability (validated vs pandapower) · operator dashboard ·
autonomous total-outage scenario · mesh partition/heal (anti-entropy) · regulatory sandbox with live code switching ·
UDP HIL wire transport · ML-KEM-768 hybrid KEM · XGBoost + Prophet + LSTM adapters · carbon entries replicated on the DAG.

## Done in v0.3
Power-flow ↔ frequency-twin co-simulation (losses, protection trips, islanding) · multi-area tie swing + AGC · derived line ratings (found placeholder-rating flaw) · DLMS-style framing + lossy-comms study · demand/grid-code loaders · liboqs ML-KEM executed · 6-act video.

## Done in v0.4
Co-sim exchange hardening (ACK/retransmit/dedup/reorder/CRC/gap detection, UDP endpoints) · user grid spec + timeline ingestion · frozen 3-step cascade demo with automation, HVDC assist, centralised-vs-edge comparison, CSV status replay · voltage-dependent loads, OLTC, shunts, AVR limit tracking · HVDC model + controls in the coupled model · 6-act video and dashboard Demo mode from one script.

## Done in v0.5
real ns-3 network model in the co-sim loop · external-process UDP federate (lossy proxy) · AVR over-excitation limiter (inverse-time) · generator protection coordinated with UFLS · assumption-sensitivity sweep with exact critical derate · LSTM executed · dashboard JS executed in jsdom.

## Done in v0.6
Your area-level data ingested (derating meaning corrected, adequacy analysis, risk-score calibration, GRID-OS vs no automation) · HVDC DC-line transient model · 8-act video with ns-3, over-excitation limiter, generator protection, HVDC transients and the new data · deterministic ns-3 loss streams.

## Done in v0.7
Sparse power flow to 9241 buses · area-data sweeps + full contingency sweep + risk-score hypothesis · multi-terminal/bipole HVDC · PSS/UEL/loss-of-sync/V-Hz · full cascading model · packet market with N-1 · correlated comms loss + DLMS association · 10^6 agents multi-process · L2 replay/pruning/snapshots/PKI/batching · GOOSE/MMS/2030.5 + latency budget · dashboard v2 · k-zone coupling + sub-second exchange · black-start model checking · fuzzing/SBOM/signed releases. See docs/V07.md.

## Done in v0.8
Windowed ARQ (50 ms exchange) · MTDC DC-capacitor dynamics · machine saturation/TGOV1/OEL · unit commitment with ramps (rolling horizon at IEEE-118 scale) · zone angles · black-start handover-first · guard v0.8 · X.509 + pip-audit · 39-bus New England grid with N-1/N-2 · distance relays + earth faults · sourced data with provenance + real-data ingestion path · Article 6.2 ledger · Opal-RT channel map + analog driver · validated config, multi-core runner, CI/CD files. Third round: zero-sequence mutual coupling, N-2 voltage follow-up, GOAO reference receiver (Python + C99). See docs/V08.md.

## Done in v0.8 fourth round
The three-part design note implemented and traced item by item (docs/SPEC_TRACE.md): harmonic-robust state vector + 30 s trend predictor, RoCoF/band/VCPI triggers, priority-LP shedding, islanding planner, packet header/quantizer/PLL/injection/micro-fee clearing, PMU and inverter drivers, AES-256-GCM channel, frequency-hopping fallback, cross-border consensus gates, kinetic loop, storage allocation, ramp coordination, P2P balancing, weather+festival forecasting, macro cross-border LP, solar-expansion sandbox, green audit, fleet updates, and the four inter-layer links (`gridos.interlayer`).

## Done in v0.8 fifth round
AI data-centre pulse smoothing and firming, edge filtering + hot/warm/cold store, MQTT-style broker and exactly-once stream, DNP3, software HSM + zero-trust command gate, lease + fencing HA with store-and-forward, look-ahead screening, failure prediction, national monitoring/alarms, theft/loss detection (docs/DOMAINS.md).

## Done in v0.8 eighth round
Rust edge/mesh crates, Go meter gateway and React/TypeScript dashboard with golden-vector conformance against the Python modules (docs/NATIVE.md).

## Done in v0.8 ninth round
V4.0 architecture boxes implemented and traced (docs/V4_ARCHITECTURE.md).

## Next (V4)
V1. AC-OPF at national size (analytic Jacobians / interior point; 118 buses currently 4.8 s). V2. Conformant IEC 62325-451 / ENTSO-E XML export validated against the official schemas. V3. IEC 62351-3 (TLS) for IEC 104 and a gateway that manages sessions/polling for the PAL adapters.
V4. DNP3 Group 41 analogue outputs. V5. Remove the three upward imports (ne39, zonegraph, injection). V6. Market clearing/settlement rules behind router contracts. V7. Run the Rust fast tier against the tier rules under PREEMPT_RT.

## Next (native)
N1. WCET/jitter of the Rust paths on a PREEMPT_RT host; GOAO receiver inside a real RT-LAB/RSCAD model. N2. DLMS wire format (HDLC/wrapper, glo/ded) and a DLMS UA run for the gateway; IEC 62351. N3. Native canonical JSON (RFC 8785) so Rust can build transactions, then decide the network-wide Ed25519 strictness rule. N4. Rust/Go parser fuzzing in CI. N5. Real-browser visual QA of `/ui`; retire `dashboard.html` after it. N6. First real execution of `native.yml`.

## Next (after v0.8; what is left is mostly data and hardware)
00c. **From the seventh round, still open**: a measured AMI/SCADA topology and meter-read delays; remote-switch (RMU) inventory for feeder reconfiguration and a branch-exchange search for large networks; sync-check relay and breaker times from a vendor; a utility's state-estimator measurement set for the FDI work; measured data-centre failure rates.
00b. **From the sixth round, still open**: measured per-phase and DT-level data to fit and test the balance/theft methods; a real feeder meter topology; a pump-turbine's own transition data; charger (OCPP) and inverter conformance tests; a ZK library audit if the proofs go beyond demonstration; settlement rules from a tariff order.
00. **From the fifth round, still open**: a measured GPU-cluster power trace; DNP3 Secure Authentication and an independent conformance run; a PKCS#11 token; multi-host HA test and Raft if state (not just leadership) must be replicated; InfluxDB/TimescaleDB at target ingest; fitting the transformer model and the theft detector on utility data; the bottom-up energy and revenue estimate behind any gain-share figure.
0. **From the design note, still open**: interoperability against real PMUs/inverters (the protocol code is tested only against my own servers), GNSS-disciplined timestamps, a real radio test of the hopping fallback, a live FX feed and a payment channel for the clearing node, measured weather and an official gazette festival calendar, utility zone/cost data for the macro and policy tools, ML-KEM / LSTM / Prophet-library runs on a machine that has the libraries.
1. **Your real data**: unit/line/relay/telemetry/LoA/emission-factor/disturbance files (`gridos data-check`), a real disturbance record to fit the frequency model, the registry's export format.
2. **Hardware**: RT-LAB / RSCAD model built from `tools/goao/goao_rx.h`, DAC card datasheet check (`PROFILES[...].verified`), `pytest -m hil` on the target, real relays/IEDs on GOOSE/MMS.
3. **Run the CI**: all five workflows have never executed (Sigstore, nightly atheris, `hil.yml`, `cloud.yml`); measure multi-core speed-up.
4. **Models**: load recovery + OLTC inside the cascade solver for weak-voltage cases; partial-parallel mutual coupling; EMT-level HVDC; convex-hull pricing in UC.
5. **Validation**: OMNeT++ run, real-browser dashboard QA, verified grid-code tables with citations.

## (superseded: the v0.7 "Next" list)
1. **Your real data**: unit sizes, ramp rates, line impedances and a longer timeline for the area-level data; settings for machine protection; real ratings (not derived) for the market.
2. **Hardware/third-party validation**: Opal-RT/RTDS channel maps, real relays/IEDs on GOOSE/MMS (+ IEC 62351), 2030.5 conformance (SunSpec/CSIP, TLS profile), DLMS UA conformance and byte-exact framing, real latency on target hardware.
3. **Run the CI**: Sigstore signing, provenance, nightly atheris, multi-core scaling of 10^6 agents.
4. **Models**: EMT/DC-capacitor dynamics for MTDC, saturation/governor in the machine model, unit commitment/ramping in the market, windowed ARQ for 50 ms exchange, tie/zone angle consistency in meshed zone graphs.
5. **Real data + models**: Grid-India / NEA / ENTSO-E / GCCIA loaders, probabilistic forecasts, LSTM on a torch machine.
6. **Compliance pack**: verified grid-code tables with citations, automated conformance suite.
7. **OMNeT++ run**, real-browser/visual dashboard QA.

## (superseded list from v0.6)
1. **OMNeT++ run** (ns-3 is done), real-browser/visual dashboard QA, real unit sizes/ramp rates/line impedances for the area-level data, multi-terminal and bipole HVDC, machine-specific protection settings.
2. **Tighter coupling**: sub-second exchange, >2 areas via general zone graph, HVDC controls in the coupled model.
3. **Real mesh transports**: UDP/LoRa adapters, DAG pruning/snapshots, PKI provisioning (replace trust-on-first-use), replay windows.
4. **Packet market**: prices, congestion rent, settlement, N-1-secure transfers using the power-flow module.
5. **Real data + models**: Grid-India / NEA / ENTSO-E / GCCIA loaders, probabilistic forecasts, validate LSTM on a torch machine.
6. **Protocol-level scale test**: DLMS/IEC 62056 meter simulators, lossy comms, 10^6 agents across processes.
7. **Hardware validation**: Opal-RT / RTDS channel maps, IEC 61850 GOOSE/MMS, IEEE 1547 / 2030.5, latency budgets.
8. **Compliance pack**: verified grid-code tables with citations, automated conformance suite.
9. **Security**: liboqs in production images, fuzzing, SBOM, signed releases, threat-model review.
10. **Dashboard v2**: live streaming (WebSocket), scenario builder, auth/roles.

## Known simplifications
Aggregate single-frequency Areas (power flow is a separate module for now); illustrative scenario parameters; demonstrative carbon method; power-flow solver is sparse from v0.7.
