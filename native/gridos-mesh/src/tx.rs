//! Transaction id and signature checks (port of `Tx.create` / `DagLedger._check_sig` for plain signatures).
//! `tx_id = hex(SHA3-256(body ‖ issuer_public_key))`; the signature is Ed25519 over `body` (canonical JSON bytes, as received).
//!
//! Strictness: `verify_strict` rejects small-order public keys and non-canonical signatures. OpenSSL (Python `cryptography`) is more permissive on
//! those adversarial encodings, so a mixed Python/Rust network can disagree on *malicious* inputs; honest signatures agree (see the vectors).

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use sha3::{Digest, Sha3_256};

fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

pub fn sha3_hex(data: &[u8]) -> String {
    hex(&Sha3_256::digest(data))
}

pub fn tx_id(body: &[u8], public: &[u8; 32]) -> String {
    let mut d = Sha3_256::new();
    d.update(body);
    d.update(public);
    hex(&d.finalize())
}

pub fn verify_sig(public: &[u8; 32], sig: &[u8], body: &[u8]) -> bool {
    match (VerifyingKey::from_bytes(public), Signature::from_slice(sig)) {
        (Ok(vk), Ok(s)) => vk.verify_strict(body, &s).is_ok(),
        _ => false,
    }
}

pub fn sign(sk: &SigningKey, body: &[u8]) -> [u8; 64] {
    sk.sign(body).to_bytes()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TxCheck {
    pub id_ok: bool,
    pub sig_ok: bool,
}

pub fn check(body: &[u8], public: &[u8; 32], sig: &[u8], claimed_id: &str) -> TxCheck {
    TxCheck {
        id_ok: tx_id(body, public) == claimed_id,
        sig_ok: verify_sig(public, sig, body),
    }
}
