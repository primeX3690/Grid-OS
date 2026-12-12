# ADR-0002 - Production hardening: Rust core, loss engines, OT security, editions, regional packs, national scale

Status: implemented (this round). Scope: the six-phase brief. This record lists what was decided, what actually runs, and - separately - where the brief was corrected or only partly met.

## 1. Language decisions (Phase 1)

| Area | Decision | Where |
|---|---|---|
| Modbus-TCP framer, IEC 60870-5-104 APCI/ASDU, DNP3 link layer (+CRC), IEEE C37.118.2 data frames (+CRC), DLMS/COSEM A-XDR | **Rust** (`rust_core/src/protocols.rs`), bounds-checked, no panics on hostile input | `native_bridge.py` falls back to Python with identical results |
| IEEE 738 heat balance (ampacity, conductor temperature) | **Rust** (`thermal.rs`), same equations as `dlr.py` (agree to 1e-9) | `native_bridge.ieee738_*` |
| Sparse direct solve for Newton-Raphson / state-estimation matrices | **Rust** (`sparse.rs`: reverse Cuthill-McKee + left-looking LU, partial pivoting) | `powerflow_sparse` uses it above 2,000 unknowns |
| Edge ring buffer with dedup, store-and-forward journal (length+CRC32 records, torn-tail recovery) | **Rust** (`edge.rs`) | `native_bridge.EdgeRing/StoreForward`, used by `adapters/resilient.py` |
| Ed25519 licence verification | **Rust** (`license.rs`, ed25519-dalek) | Python fallback via `cryptography` |
| NR Jacobian assembly (J11/J12/J21/J22 straight into CSR), the whole NR inner loop, WLS state estimation (sparse H, gain matrix, LU step) | **Rust** (`nr_se.rs`; PyO3 `nr_jacobian_csr`, `nr_solve_polar`, `wls_estimate`, `wls_jacobian_csr`) | `native_bridge.nr_*/wls_*`; `powerflow_sparse` and `Estimator(backend="auto")` fall back to the scipy/NumPy path when the extension is absent; `GRIDOS_DISABLE_NATIVE=1` forces it |
| DNP3/DLMS application layers | **stay Python** (see section 4) | |
| Forecasting, loss detection, AC-OPF, markets, FastAPI | **Python** (as briefed) | |
| C/C++ FFI | **not needed**: PyO3 covers every boundary; no C code was added | |

Python <-> Rust boundary: byte buffers are borrowed as `&[u8]`; NumPy float arrays cross as contiguous slices (the CSR solve copies only index arrays to `i64`). Parse cost measured on this host: Modbus ADU 0.5 us, C37.118 data frame 1.2 us, DNP3 link frame 0.3 us (call overhead included).

## 2. Modules added or changed

* Phase 2 (loss engines): `l1_twin/dlr_realtime.py` (IEEE 738 + CIGRE TB 601, sag/clearance, weather fusion, alerts), `l5_intel/forecast_prob.py` (P10/P50/P90, 15 min-48 h, conformal widening, dust-front nowcast), `l4_ai/bess_h2_cooptimizer.py` (two-stage LP: BESS + electrolyser + curtailment + DSM penalties + negative prices), `l5_intel/dtr_audit.py` + `l1_twin/dlms_tamper.py` (energy balance, NNLS theft pinpointing), `l1_twin/transformer_c5791.py` (C57.91 hot-spot/ageing, Duval 1, IEC 60599 ratios, RUL, relief), `l4_ai/vvo_cvr.py` (unbalanced 3-phase sweep, OLTC + caps + 1547 volt-var), `l4_ai/protection_budget.py`.
* Phase 3: `adapters/` (`LiveFieldAdapter` on real sockets, `SimulationAdapter`, reconnect with full jitter, monotonic clock, `EdgeUplink` with safe-mode hook, mTLS contexts, role/dual-control `ActuationGuard`, hash-chained HMAC audit log).
* Phase 4: `licensing/` (editions, Ed25519 tokens, manager, worker registry), `api/license_gate.py` (403 `LicenseScopeError`), `api/modules_api.py`, UI `license.tsx`.
* Phase 5: appended to the files named in the brief (`pulse.py`, `wildfire_psps.py`, `derms_vpp.py`, `freq_aggregate.py`, `hvdc_mtdc_dyn.py`, `surplus_sinks.py`/`market.py`, `transformer_thermal.py`, `dlr.py`, `forecast_ext.py`, `water_energy.py`) plus `l4_ai/district_cooling.py`.
* Phase 6: `nominal.py` (single source of 50/60 Hz, omega, base MVA), `freq_turbulence.py`, `synthetic_grid.py`, `hil_generic.py`, `tagmap.py`, `gridcode_yaml.py` + `configs/gridcodes/`, `configs/regions/`, `regional_pack.py`, `l3_packets/market_coupled.py`, `l2_mesh/cryptosuite.py`, `onboard/` (`gridos onboard --profile`).
* Edition 4 gaps filled with scoped subsets: `l1_twin/sunspec_models.py` (decode of inverter models 101-103 from a register capture; the pre-existing `sunspec.py` device simulator is unchanged), `l4_ai/ocpp_smart_charging.py` (fleet LP + OCPP 2.0.1 SetChargingProfile).

## 3. Corrections to the brief (things that were wrong or not physically credible)

1. **"Sub-cycle" high-impedance-fault islanding.** A downed conductor draws 5-50 A; no relay can *detect* that in under a cycle with confidence. The detector needs three confirmed 4-cycle windows (about 0.2-0.3 s at 60 Hz). What is sub-cycle is the *islanding action* after the decision (static switch, 6 ms). Measured: arcs >= 25 A on a 300 A feeder detected in every trial including harmonic-rich load, 0 false trips in 48 switching/step scenarios; a 15 A arc on a harmonic-rich feeder is **not** reliably detected.
2. **"<5 ms" protocol parsers.** The parsers take about 1 us, but end-to-end latency of a Python/Linux process cannot be guaranteed below 5 ms; that needs PREEMPT_RT or a protection relay. The claim is limited to parse time.
3. **"Remove all hardcoded 50/60".** All 25 function/dataclass defaults were converted (and a test forbids new ones). Region presets (`regions.py`), the ENTSO-E reference parameter set and the explicit KSA 60 Hz scenario stay explicit on purpose: they *are* region data.
4. **Licensing cannot be absolute.** Software the customer can modify can have its checks removed. The scheme gives signed, expiring, hardware-bindable, revocable entitlements and a gate that fails closed; hard enforcement also needs signed binaries, an HSM/TPM-bound `hw` claim and contract terms. Sandbox (all modules) is the default only when no token is configured and `GRIDOS_ENV` is not `production`; set `GRIDOS_ENV=production` (or `GRIDOS_LICENSE_MODE=enforced`) on every customer deployment.
5. **KLU / 100k buses.** KLU (SuiteSparse) is not bundled; the Rust solver is RCM + LU, which suits near-planar transmission graphs. Densely meshed graphs with large fill-in need KLU/CHOLMOD or the BiCGSTAB path. Measured: 100,000-bus synthetic AC Newton-Raphson, 6 iterations, 5.9 s (this sandbox).
6. **HIL vendor layouts** (Opal-RT, RTDS GTNET-SKT, Typhoon) are *configurable assumptions*. No vendor SDK is bundled; verify with a loopback against the real device and override via `load_profile`.
7. **Grid-code numbers** in `configs/gridcodes/` are illustrative (`verified: false`) and the DLMS tamper-code table is a placeholder: both must be replaced with the utility's approved values (the tools refuse nothing, but `sync-protection` prints a warning until `verified: true`).
8. **FIPS 140-3**: the suites use FIPS-approved algorithms; `module_validated` is false unless the operator sets it from the HSM certificate. eIDAS and sovereign suites: eIDAS ECDSA-brainpool is provided; national algorithms (SM2/GOST) are a plug-in interface, none bundled.

## 4. Not done in this round (stated plainly)

* DNP3 transport/application layer, DLMS HDLC/ACSE association, C37.118 CFG-2/command frames.
* IEEE 2030.5 TLS transport and EXI codec, ISO 15118 EXI/TLS/PnC (the XML schema layer, registration, FunctionSetAssignments, V2GTP framing and V2G session logic exist: see docs/CHANGELOG r15); OCPP transport (only message construction/validation); SunSpec models other than 101-103 in the new decoder.
* `ui/` hides panels per licence for the existing panels; no new React panels were built for the new engines (they are exposed through `/api/v4/*`).
* The dataplane (`edge_filter`, `tsdb`) is not re-plumbed onto `EdgeRing/StoreForward`; `EdgeUplink` is the new path for edge-to-cloud delivery.
* A prebuilt Rust wheel is not shipped (built for Linux here); Windows users build once with `maturin` (see `docs/PRODUCTION_GUIDE.md`). Everything runs without it.
