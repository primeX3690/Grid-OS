# GRID-OS Architecture

## Design principles
1. **Edge-first**: every safety loop (inertia, droop, UFLS, black start) runs from *local* frequency only — no Internet, no GPS, no central server.
2. **Layer contracts are narrow**: higher layers advise, lower layers never wait for them.
3. **CPU-only**: numpy/scipy/sklearn; no GPU, no cloud dependency.
4. **No fake claims**: every feature is exercised by a test; unverifiable items are flagged in code.

## Layers and modules
Current as of the fifth round (v0.8.0). The per-round "additions" sections further down say when each module arrived; this table is the whole map.

| Layer | Package | Modules | Responsibility |
|---|---|---|---|
| L1 | `gridos.l1_twin` | physics: `components`, `area`, `grid`, `multiarea`, `coupling`, `cascade`, `machine`, `hvdc`, `hvdc_dynamic`, `hvdc_multi`, `hvdc_mtdc_dyn`, `freq_aggregate`, `zonegraph` · network: `powerflow`, `powerflow_sparse`, `ne39`, `gridspec`, `gridspec_v2` · protection: `distance_relay`, `earth_fault`, `dlr` (dynamic line rating), `smart_meter`, `der_gateway`, `generation_profiles`, `resync` · state: `state_vector`, `pmu` · field protocols: `iec61850` (GOOSE/MMS), `dnp3`, `dlms`, `ieee2030_5`, `modbus_tcp`, `sunspec`, `telemetry` · HIL: `hil`, `hil_udp`, `hil_driver`, `hil_channelmap`, `goao_rx` | Swing-equation physics per area, AC/DC and sparse power flow (PEGASE 9241 scale), typed AC/HVDC ties, machine and relay models, field-protocol codecs, HIL bridge |
| L2 | `gridos.l2_mesh` | `crypto`, `pqc`, `pki`, `x509pki`, `dag`, `batch`, `trust`, `mesh`, `replay`, `fhss`, `border`, `hsm`, `zerotrust`, `did_zkp`, `tamper_ledger` | Ed25519-signed DAG ledger, gossip, hybrid PQC channel, PKI, replay window, frequency hopping, cross-border gates, HSM abstraction and zero-trust command gate |
| L3 | `gridos.l3_packets` | `router`, `planner`, `header`, `quantizer`, `injection`, `clearing`, `market`, `uc`, `article6`, `thermal_routing` | Packet routing and planning, 64-byte signed header, energy quanta, clearing/settlement, market and unit commitment, Article 6 accounting |
| L4 | `gridos.l4_ai` | `controllers`, `agc`, `edge_agent`, `black_start`, `black_start_fsm`, `cascade_guard`, `cascade_protection`, `anomaly_trigger`, `priority_sched`, `islanding`, `rerouting`, `kinetic`, `gen_protection`, `voltage`, `dispatch`, `storage_alloc`, `renewable_coord`, `p2p`, `phase_balance`, `reactive`, `surplus_sinks`, `ev_shaping`, `control_envelope`, `feeder_reconfig`, `microgrid`, `p2p_market` | Edge control loops, black start (model-checked), cascade protection (S_t -> A_x -> execution), shedding, islanding, kinetic command loop, dispatch and storage allocation |
| L5 | `gridos.l5_intel` | forecasting: `forecast`, `forecast_ext`, `regions` · planning: `macro_alloc`, `policy_sim`, `fleet`, `carbon`, `green_audit`, `compliance`, `sandbox` · data: `data_ingest`, `real_data`, `loaders` · operations: `monitor`, `lookahead`, `failure_prediction`, `loss_detection`, `differential`, `billing_anomaly`, `settlement`, `preemptive_dispatch`, `expansion`, `ami_vee`, `fdi` | Forecasts, 24 h allocation, fleet updates, carbon ledger, data validation, national monitoring and alarms, look-ahead screening, asset failure prediction, theft/loss detection |
| Inter-layer | `gridos.interlayer` | `l1_l2`, `l2_l3`, `l3_l4`, `l4_l5`, `bus` | The four link contracts of the design note, and the enforced input/output matrix with non-blocking layers |
| Domains | `gridos.datacenter` | `datacenter.pulse`, `datacenter.availability` | AI data-centre pulse load / captive-renewable firming |
| Data plane | `gridos.dataplane`, `gridos.ha` | `dataplane.edge_filter`, `dataplane.tsdb`, `dataplane.transport`, `dataplane.ingest_gateway`, `ha.edge_node` | Edge filtering, hot/warm/cold time-series store, MQTT-style broker and TCP stream with exactly-once delivery, lease + fencing high availability, store-and-forward |
| Sim | `gridos.sim` | `scenarios`, `spec_demos`, `domain_demos`, `field_demos`, `central_demos`, `live_replay`, `acts_v2`, `video_v2`, `cli`, `render`, `acts`, `scale`, `scale_mp`, `comms`, `comms_corr`, `cascade_demo`, `cascade_study`, `adequacy_demo`, `area_sweeps`, `machine_demo`, `mtdc_dyn_demo`, `ne39_cascade`, `zone_study`, `latency_budget`, `long_timeline`, `fuzz`, `fuzz_targets`, `demo_data` | Reproducible scenarios, CLI, studies, fuzzing, video renderer |
| Co-sim | `gridos.cosim` | `protocol`, `link`, `federate`, `ns3_link`, `arq` | Exactly-once ordered exchange, impaired links, UDP endpoints, lock-step master, ns-3 bridge |
| API/UI | `gridos.api` | `app`, `v2`, `auth`, `ledger_api`, `scenario_builder`, `static/` | FastAPI control plane and operator dashboard |

## Data flow (one control cycle)
```
telemetry (L1) ──► twin state ──► L4 edge agent (local, ms) ──► battery/gen setpoints
                        │                                     
                        ├──► L2 signed telemetry tx ──► peers verify (signature + physics consensus)
                        └──► L5 forecast ──► L3 plan packets ──► router ──► tie schedules ──► areas
```

## Failure model
* Comms down → `EdgeAgent.comms_up=False`: remote dispatch ignored, local loops continue.
* Node hacked → forged signature rejected at first hop; authentic-but-lying node out-voted by robust median; accusations spread by signed votes (quorum).
* Node destroyed (EMP) → gossip routes around it; ledger replicas stay consistent.
* Blackout → `BlackStartOrchestrator` re-energizes, cranks units, picks up loads by priority within instantly-available power, hands over grid-forming to grid-following.

## Scaling
The Area model is O(units) per step and runs per edge device; fleet scale comes from sharding Areas across devices and exchanging only ties/packets/ledger txs. Million-meter scale is an architecture property (compute at the edge), validated here only to the single-process level — see ROADMAP "Scale proof".

## Coupled co-simulation (v0.3)
```
frequency twin (MultiAreaSystem, dt 20 ms)            bus-level network (AC Newton-Raphson, every 0.5 s)
  areas: swing eq + governors + UFLS + AGC   ──load/gen scaling──►  bus loads & generator P per zone
  AC ties: P = T·sin(δ), dδ/dt = 2π(f_a−f_b) ◄─T = Σ baseMVA/x of boundary branches, initial flow from PF
  area.loss_mw                              ◄─── branch losses ─────  per-zone losses
  load shed / generator trip                ◄─── islanding ─────────  buses cut off by protection trips
                                             ◄─── overload > 130 % for 2 s → branch trip
```
An area with no voltage/frequency source or |Δf| > 10 % blacks out (`Area.step`), which removes it from the network solve.

## Cascade protection and voltage/HVDC in the loop (v0.4)
`CascadeGuard` (L4, edge-resident) watches monitored-line loading each 0.1 s coupling step: Step 1 line failure → Step 2 neighbour overload (breaker timer starts) → Step 3 HVDC re-dispatch, else minimum priority-ordered shed chosen by what-if AC power flows (`CoupledGrid.preview_loading`), all inside the breaker delay. `VoltageController` (OLTC, switched shunts) and `HVDCController` (const-P, frequency support, EPC) plug into `CoupledGrid`/`MultiAreaSystem`; HVDC links appear in the frequency twin as controlled area imports and in the network as converter injections (VSC reactive support, LCC absorption).

## v0.6 additions
`hvdc_dynamic.DCLineModel` (DC-side transients) plugs into `HVDCLink.dynamic`; `gen_protection.GeneratorProtection` (frequency/voltage stages)
and an inverse-time over-excitation limiter (`CoupledGrid(oel=...)`) join the coupled model; `gridspec_v2` + `sim/adequacy_demo` ingest
the area-level capacity/limit data and compare no automation with the GRID-OS adequacy guard; `cosim.ns3_link.Ns3Link` runs the exchange over
real ns-3; `ExternalControlFederate` talks to any UDP process.

## v0.7 additions
**L1**: `powerflow_sparse` (CSR Ybus, analytic sparse Jacobian, SuperLU; auto from 400 buses), `hvdc_multi` (MTDC network solve, droop, bipole), `machine` (SMIB with AVR/PSS/UEL), `cascade` (event-driven cascading model with optional guard), `iec61850` (GOOSE codec, MMS adapter), `ieee2030_5` (DER server/client: schema-validated EndDevice registration, FunctionSetAssignments, DERProgram/DERControl, EXI negotiation), `iso15118` (V2G schedules, message set, V2GTP, SECC/EVCC), `dlms` (association layer), `zonegraph` (k-zone coupling).
**L2**: `replay` (sliding window), `dag` pruning + quorum-signed snapshots, `pki` (root -> issuing CA -> node, CRL), `batch` (Merkle signature batching). **L3**: `market` (LMPs, congestion rent, N-1-secure dispatch, transfers). **L4**: `black_start_fsm` (explicit transition system, model checking). **Sim**: `area_sweeps`, `comms_corr`, `scale_mp` (10^6 agents over workers), `latency_budget`, `fuzz`/`fuzz_targets`. **API**: `v2` + `auth` + `scenario_builder` (login/roles, WebSocket live run).

## v0.8 additions
**L1**: `ne39` (39-bus New England grid, N-1/N-2/frequency sweeps), `distance_relay`, `earth_fault`, `hvdc_mtdc_dyn` (DC-capacitor dynamics), `machine` saturation + TGOV1 + OEL, `multiarea` zone angles (Kirchhoff holds around every loop), `freq_aggregate` (fit/validate against a disturbance record), `hil_channelmap` + `hil_driver` (16-channel analog output, backends, watchdog, fixed-step loop).
**L2**: `x509pki` (DER certificates/CRLs). **L3**: `uc` (MILP unit commitment with ramps, rolling horizon), `article6` (ITMO / corresponding-adjustment ledger). **L4**: black-start handover-first, guard policy v0.8. **L5**: `real_data` (sourced facts + provenance), `data_ingest` (loaders/validators/appliers for real data). **Co-sim**: `arq` (windowed selective repeat, 50 ms exchange). **API**: `ledger_api` (roles, audit chain). **Root**: `config` (validated TOML + env overrides), `parallel` (order-preserving `pmap`, shards). **Deployment**: `ci/`, `configs/`, `Dockerfile`, `docker-compose.yml`, workflows `ci`/`fuzz`/`release`/`cloud`/`hil`.

## v0.8 third round
`earth_fault` gains zero-sequence mutual coupling (parallel lines are stamped from their primitive impedance matrix); `sim/ne39_cascade.n2_voltage_followup` runs the cascade model from the AC N-2 voltage cases; `l1_twin/goao_rx` + `tools/goao/goao_rx.h` are the reference receiver for the `hil_driver` GOAO frame (Python and C99 variants kept identical by a cross-check test).

## v0.8 fourth round (design-note layers)
New modules per layer: L1 `state_vector`, `pmu`; L2 `fhss`, `border` (+ AES-256-GCM option in `pqc`); L3 `header`, `quantizer`, `injection`, `clearing`; L4 `anomaly_trigger`, `priority_sched`, `islanding`, `rerouting`, `cascade_protection`, `kinetic`, `storage_alloc`, `renewable_coord`, `p2p`; L5 `forecast_ext`, `macro_alloc`, `policy_sim`, `green_audit`, `fleet`; new package `gridos.interlayer` (`l1_l2`, `l2_l3`, `l3_l4`, `l4_l5`).
Data flow added: S_t (harmonic-filtered, 30 s predicted) -> A_x -> {shed by priority | reroute | island} -> kinetic commands; state vector -> ledger -> packet validator -> packets -> interrupt (route change / storage) ; L4 snapshots -> L5 -> signed config -> edge (inside a local safety envelope). Item-by-item map and limits: docs/SPEC_TRACE.md.

## Known simplifications (unchanged in spirit)
Aggregate single-frequency areas per zone; RMS-level HVDC/machine models; DC-network market and UC; quasi-steady cascade model; illustrative protection settings; no hardware, CI or registry run (see README "Honest scope notes").

## v0.8 fifth round (domains and data plane) — see docs/DOMAINS.md
```
sensors/PMU/meters ──► dataplane.edge_filter ──► dataplane.transport (MQTT-style broker | TCP stream, exactly-once) ──► dataplane.tsdb (hot / warm / cold)
                              │ raw only around anomalies                                                         │
field protocols (IEC 61850, DNP3) ◄── l2_mesh.zerotrust (signature, role, replay, rate, two-person) ◄── l4_ai.kinetic ◄── l5 look-ahead / failure prediction
substation: ha.edge_node (3 replicas, lease + fencing token, autonomous mode, store-and-forward uplink)
domains: datacenter.pulse (pulse smoothing, captive-renewable firming)
```

## v0.8 sixth round (field losses, generation stages) — see docs/FIELD_AND_GENERATION.md
```
L1 sensors / smart meters ──► interlayer.bus (declared matrix, non-blocking) ──► L4 trip path (L2, L3, L5 may be stalled)
meters + feeder + DT energy ──► l5_intel.differential (I^2R subtracted, uncertainty-aware, localised to the unmetered span) ──► inspection order
smart_meter events ──► l2_mesh.tamper_ledger (signed, edit-evident) ──► DisconnectPolicy ──► l2_mesh.zerotrust gate (two-person) ──► meter relay
l5 forecast ──► l5_intel.preemptive_dispatch ──► thermal / hydro (surplus_sinks: minutes, not ms) ; nuclear = fixed injection, never commanded
profiles.py: what each deployment (control room / substation / DT edge / meter only) can and cannot do with the hardware that exists
```

## v0.8 seventh round (centralised core, resilience, video v2) — see docs/CENTRAL_AND_VIDEO.md
```
existing SCADA hub / meters ──► dataplane.ingest_gateway ──► l5_intel.ami_vee (validate, estimate, gate) ──► l5_intel.differential ──► inspection orders
l4_ai.control_envelope: which actions a server may take over which link (protection never; AGC, feeder reconfiguration, capacitor banks, meter disconnect yes)
l4_ai.feeder_reconfig (remote tie switches, make-before-break) | l4_ai.microgrid + l1_twin.resync (island, PLL, sync-check) | l4_ai.p2p_market | l5_intel.fdi (bad data, PMU cross-check)
sim.live_replay: random theft / outages / duplicates / faults through the whole chain; sim.video_v2: the 8-act demo built from these models
```
