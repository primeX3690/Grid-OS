# Security notes
* Identities: Ed25519; tx id = SHA3-256(body‖pubkey); signature over canonical JSON.
* Key establishment: `HybridKEM` = ML-KEM-768 ⊕ X25519 via HKDF (secure if either holds). Backend order: liboqs (executed in CI-like check here with a minimal build) → pure-Python `kyber-py` (not constant-time) → X25519 only, in which case `pqc_active=false` is reported.
* Channel: ChaCha20-Poly1305, random 96-bit nonce, AAD binding.
* Byzantine handling: robust-median plausibility, reputation decay, local quarantine + signed accusation votes (quorum).
* Known gaps: trust-on-first-use key discovery in simulation; no replay-window enforcement; no hardware root of trust; liboqs here built without OpenSSL.
