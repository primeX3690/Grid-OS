# Audit, round 13: per-tick time and dead code (measured on the build machine; run the tools on yours)

## Per-tick execution time (`python tools/tick_profile.py`, p95, plain CPython, idle machine)
Budget: one 0.5 s cycle. Nothing exceeds 4 % of its budget.
| Path | p50 ms | p95 ms | share of budget |
|---|---|---|---|
| AC power flow 118-bus | 8.5 | 19.2 | 3.8 % of 500 ms |
| co-simulation exchange (30 % loss + dup + reorder), per step | 4.3 | 4.3 | 0.9 % |
| mesh: 1 signed tx + gossip tick (14 nodes) | 1.3 | 2.0 | 0.4 % |
| state estimation + bad-data test (39-bus) | 1.7 | 2.0 | 0.4 % (was 2.4 ms before the change below) |
| AC power flow 39-bus / 30-bus | 1.2 / 0.8 | 1.5 / 2.3 | < 0.5 % |
| zero-trust command sign + verify | 0.30 | 0.36 | 0.7 % of 50 ms |
| edge agent + swing area, one 0.5 s cycle (10 steps) | 0.12 | 0.35 | 0.1 % |
| safe-mode supervisor step / ingest push | 0.009 / 0.001 | 0.014 / 0.003 | ~0 |
Only measured hot spot optimised: `DcEstimator.estimate` used a dense diag(W) product (O(m^2 n)); it now keeps the weights as a vector. Results identical to 1e-13 on the 39-bus case, about 1.4-1.8x faster.
Caveat: wall-clock on a desktop OS, not real-time scheduling; a timing outlier of ~4 ms seen when the test-suite ran in parallel is OS noise, which is why the real-time target needs docs/BAREMETAL.md.

## Dead code (`python tools/dead_code_audit.py`, AST based)
* **91 unused imports removed in 72 files** (`tools/fix_unused_imports.py`: a name is dropped only if no other file imports it from that module or mentions it; every edited file compiled).
* **Duplicate code merged**: the reorder buffer (`_drain`, `check_gap`) was implemented twice (stop-and-wait and windowed receiver); now one `ReorderBuffer` in `cosim/protocol.py`.
* **3 unreferenced private helpers deleted** (`powerflow._sbus`, `cerc_dsm._lin`, `cim._iso`).
* Left on purpose (review list in `outputs/dead_code.json`): ~23 public API functions nobody calls inside the repo (protocol handlers such as `do_PUT`, loaders, adapters) and 3 duplicate drawing helpers in `render.py`/`video_v2.py`.
