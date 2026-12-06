//! GRID-OS edge hot path (Layer 1 / Layer 4 real-time logic), ported from the Python reference modules.
//!
//! | module        | Python reference                          | what it is                                                          |
//! |---------------|-------------------------------------------|---------------------------------------------------------------------|
//! | [`goao`]      | `l1_twin/goao_rx.py`, `hil_driver.py`     | GOAO UDP frame codec + receiver state machine + watchdog            |
//! | [`trigger`]   | `l4_ai/anomaly_trigger.py`                | RoCoF / band / VCPI / phase triggers                                |
//! | [`relay`]     | `l1_twin/distance_relay.py`               | mho / quadrilateral zone test, trip time, POTT                      |
//! | [`blackstart`]| `l4_ai/black_start_fsm.py`                | black-start transition system, exhaustive model check, trace check  |
//!
//! Design rules: no heap allocation on the per-sample paths (`goao::Receiver::feed`, `relay::*`), no panics on malformed input, no
//! dependencies, no `unsafe`. Correctness is defined by *conformance with the Python modules* on shared golden vectors
//! (`native/conformance/*.json`, produced by `tools/native_conformance.py`); see `tests/conformance.rs`.
#![forbid(unsafe_code)]

pub mod blackstart;
pub mod goao;
pub mod relay;
pub mod trigger;
