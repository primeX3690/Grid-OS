# Native ports and the TypeScript dashboard (v0.8, eighth round)

Layer-by-layer language plan, implemented where it pays off and conformance-tested against the Python code that stays the executable specification.

| Layer / job | Language | Where | Python reference (kept) |
|---|---|---|---|
| L1/L4 edge hot path: GOAO receiver + watchdog, anomaly trigger (RoCoF/band/VCPI/phase), distance-relay zone decision, black-start transition system + model checker | **Rust** | `native/gridos-edge` (+ `goao_rx` UDP binary) | `l1_twin/goao_rx.py`, `l4_ai/anomaly_trigger.py`, `l1_twin/distance_relay.py`, `l4_ai/black_start_fsm.py` |
| L2 data plane: per-issuer replay window, Merkle-batched Ed25519 verification, tx id/signature check, admission pipeline | **Rust** | `native/gridos-mesh` | `l2_mesh/replay.py`, `batch.py`, `dag.py` |
| Meter ingest (L1 field side): authenticated telemetry, DLMS TLV parse, HLS5 GMAC, replay window, tamper detectors, sharded UDP gateway | **Go** | `native/meter-gateway` | `l1_twin/dlms.py`, `smart_meter.py`, `l2_mesh/replay.py` |
| Operator dashboard | **TypeScript / React** | `ui/` (built to `src/gridos/api/static/app`, served at `/ui`) | `api/static/dashboard.html` (still served at `/`) |
| L3 market/packets, L4 optimisation, L5 forecasting/carbon/compliance, digital twin, studies | **Python** (unchanged) | `src/gridos/**` | — |

What was **not** ported, and why: L3–L5 and the twin are optimisation/ML/simulation code where NumPy/SciPy/PyTorch are the standard tools; the DAG graph logic
(parents, tips, orphans, quarantine, pruning/snapshots), PKI and ML-KEM (`pqc.py`) stay in Python — the Rust crate is the per-frame admission check, not a second ledger.
`pqc.py` in particular is not converted: a Rust ML-KEM would need an audited crate on a newer toolchain than the 1.75 used here.

## Conformance (this is what "the port is correct" means)
`python tools/native_conformance.py` runs the Python modules on seeded inputs and writes `native/conformance/*.json`; each native suite replays the same inputs.
`python tools/native_conformance.py --check` (and `tests/test_native_ui.py`) fails if the committed vectors differ from a fresh Python run.

| Suite | What is compared | Size |
|---|---|---|
| Rust `goao` | result code, state, 16 codes, 16 volts, 9 counters after **every** step (wrap-around sequences, CRC/length/magic/bits errors, dup/old/gap, watchdog, hold/zero) | 60 receivers, ~4 800 steps |
| Rust `trigger` | every emitted event (kind, level, where, value, action, t); VCPI kernel against real two-bus power-flow solutions up to the nose | 40 streams x 250 samples + 60 threshold sets + kernel sweep |
| Rust `relay` | zone 1/zone 2 membership (mho + quadrilateral), trip times, POTT clearing | 600 cases |
| Rust `blackstart` | states, transitions, every violation with its path, stalled states, stuck count, shortest trace to COMPLETE, adequacy tests; trace-grammar messages byte for byte | 120 model checks (incl. seeded guard bugs) + 300 traces |
| Rust `replay` | every check result across window sizes 1…1024 (non-multiples of 64 included) | ~10 800 ops |
| Rust `batch` | sealed batches are **byte-identical** to Python's (Ed25519 is deterministic); verify/tamper results incl. "one signature check per batch" | 12 batch sizes + 7 tamper kinds |
| Rust `tx` | id check and signature check, honest and mutated | 40 transactions |
| Go | TLV parse (valid + malformed), GMAC tags, frame verdicts + tamper events for 20 x 120 frames, tamper detector, concurrent gateway counts, `-race` | all eight verdicts exercised |
| TypeScript | the whole dashboard renders against **real API responses** captured from the Python server (`tools/ui_fixtures.py`); chart math, stream reducer, API client | 19 tests |

Divergences you should know about:
* **Ed25519 strictness**: Rust uses `verify_strict` (rejects small-order keys / non-canonical signatures); OpenSSL in Python's `cryptography` is more permissive on those adversarial encodings.
  Honest signatures agree (tested); a mixed Python/Rust network could disagree on *maliciously crafted* ones. Decide the network-wide rule before mixing implementations.
* **Canonical JSON** is still built in Python (`canonical()`); the Rust verifier takes the body bytes as received. Float formatting differs between languages, so building bodies natively needs a spec (e.g. RFC 8785) first.
* The meter frame **`MTR1`** is a project format (below), authenticated with the DLMS GMAC primitive. It is not a DLMS/COSEM wire format and has not met a real meter or the DLMS UA tool.

## Measured here (shared 1-core sandbox, no real-time kernel — orders of magnitude, not WCET)
| Call | Python | Rust |
|---|---|---|
| `GoaoReceiver.feed` (valid 46-byte frame) | 7 070 ns | 68 ns |
| distance-relay `trip_time` | 823 ns | 25 ns |
| `update_frequency` (RoCoF + band) | 2 156 ns | 72 ns |

`cargo run --release -p gridos-mesh --example bench` (200 000 transactions, 1 thread): plain Ed25519 ≈ 21 k tx/s; Merkle batch N=64 ≈ 174 k tx/s (3 125 signature checks for 200 000 tx); replay window ≈ 238 M frames/s.
`meter-gateway bench -frames 600000 -meters 2000 -shards 1`: ≈ 2.7 M authenticated frames/s (in memory, AES-GCM per frame, no NIC). Python timings are averages and exclude garbage-collection pauses, which are the actual hazard on a protection path; the Rust path has none, but a PREEMPT_RT host, core isolation and a measured worst case are still required (`docs/BAREMETAL.md`).

## Build and run
```bash
make native-test            # cargo test (edge + mesh), go test -race, npm test
cd native && cargo run --release -p gridos-edge --bin goao_rx -- --port 5005
cd native/meter-gateway && go run ./cmd/meter-gateway serve -keys meters.json -listen :9162 -shards 4 -events events.jsonl -metrics :9163
cd ui && npm ci && npm run build        # then: gridos serve → http://localhost:8080/ui/
```
Rust 1.75 was used (distribution toolchain). `Cargo.lock` pins `zeroize 1.8.1` and `base64ct 1.6.0` because their newest releases need a newer Cargo; with a current toolchain `cargo update` is fine.
`panic = "abort"` in the release profile: a relay process must not unwind; let systemd/the watchdog restart it into the safe state.

### Optional Python hot-path extension
`rust_core/` is a separate PyO3/maturin extension. It provides CSR BiCGSTAB, Swinging Door, PMU interpolation, IEC inverse-time, and breaker-failure timer kernels. Install/build with a Rust toolchain using `cd rust_core && maturin develop --release`; Python keeps SciPy/Python fallbacks when the module is absent or a sparse iterative solve does not converge. The Rust sparse solve is an iterative option, not a promise of sub-millisecond timing or a certified relay implementation. `python tools/benchmark_rust_core.py` writes measured latency and speedup (when available) to `outputs/rust_benchmark.json`. The launcher `python start_live_dashboard.py` builds `ui/`, serves the FastAPI app on `127.0.0.1:8000`, and opens `/ui/`; the SLD is illustrative/read-only.

## MTR1 telemetry frame (network byte order, 70 bytes)
`"MTR1" | version u8 (=1) | meter id u64 | invocation counter u32 | t f64 | flags u8 (bit0 = cover closed) | B[mT] f64 | I_phase f64 | I_neutral f64 | P[W] f64 | GMAC tag 12`
Tag = AES-GCM(empty plaintext) over `SC(0x10) || AK || first 58 bytes`, IV = system title (8) || IC (4), **last** 12 bytes of the 16-byte tag (as `dlms.gmac_tag`). Check order: length → header → meter known → tag (constant time) →
replay window on the IC → tamper detectors. A frame that fails authentication never consumes an IC. Keys file: `{"<id>": {"title": hex8, "ek": hex16, "ak": hex16}}`. Tamper events are JSON lines `{"meter","t","kind"}`; the gateway never cuts supply
(that stays the gated two-person path in `l2_mesh/zerotrust`).

## Open (needs hardware, a vendor, or a longer run — nothing here was run on a target)
* Worst-case execution time and jitter of the Rust paths on a PREEMPT_RT, core-isolated host; the GOAO receiver inside an RT-LAB/RSCAD model (the vendor part is only "write volts to the DAC").
* Interoperability: a real PMU/IED/meter; DLMS wire format (HDLC/wrapper, glo/ded ciphering) for the gateway instead of the project frame; IEC 62351.
* Browser QA of `/ui`: done in headless **Firefox** at 1400 px and 420 px (`ui/e2e/browser_check.py`: all panels load, no error line, 14 charts contain drawn pixels, map routes present, no horizontal scroll, demo-act highlighting). **Not** done: Chrome/Edge/Safari, real touch devices, accessibility audit. Vitest (jsdom) still covers logic only. The legacy dashboard remains at `/`.
* CI never executed on GitHub (`native.yml`, `ci.yml`). Locally verified instead: `cargo fmt --check`, `cargo clippy -D warnings` (this found and fixed two lints), `npm audit` (0 vulnerabilities), YAML parse. `actionlint` could not be installed here. A newer stable Rust than 1.75 may add lints.
* Fuzzing of the Rust/Go parsers (`cargo fuzz`, `go test -fuzz`) — the Python harnesses in `tools/fuzz` do not cover them yet.
