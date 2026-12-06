//! GRID-OS Layer 2 data plane (admission path), ported from the Python mesh and conformance-tested against it.
//!
//! | module     | Python reference            | what it is                                                                              |
//! |------------|-----------------------------|-----------------------------------------------------------------------------------------|
//! | [`replay`] | `l2_mesh/replay.py`         | per-issuer sliding replay window (ring bitmap, O(1) per frame)                          |
//! | [`batch`]  | `l2_mesh/batch.py`          | SHA3-256 Merkle batching: one Ed25519 signature authenticates up to N transactions      |
//! | [`tx`]     | `l2_mesh/dag.py` (`Tx`)     | transaction id = SHA3-256(body ‖ issuer key), Ed25519 signature check                    |
//! | [`ingress`]| `l2_mesh/dag.py` (ingress)  | admission pipeline: key lookup → replay window → id → signature (plain or batch) → accept|
//!
//! What stays in Python: the DAG graph logic (parents, tips, orphans, quarantine, pruning/snapshots), PKI and the post-quantum KEM (`pqc.py`).
//! The body bytes are taken as given on the wire; canonical-JSON *construction* stays in Python (float formatting differs between languages).
#![forbid(unsafe_code)]

pub mod batch;
pub mod ingress;
pub mod replay;
pub mod tx;
