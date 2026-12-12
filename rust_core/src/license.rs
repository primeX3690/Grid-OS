//! Ed25519 license-token verification. Token = "GOSL1." + b64url(payload_json) + "." + b64url(signature over the payload bytes).
//! Verification checks the signature against the pinned public key and the nbf/exp window; the caller gets the payload JSON.
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
pub fn license_verify(token: &str, public_key: &[u8], now: i64) -> PyResult<String> {
    let rest = token
        .strip_prefix("GOSL1.")
        .ok_or_else(|| PyValueError::new_err("bad token prefix"))?;
    let (p, s) = rest
        .split_once('.')
        .ok_or_else(|| PyValueError::new_err("bad token layout"))?;
    let payload = URL_SAFE_NO_PAD
        .decode(p)
        .map_err(|_| PyValueError::new_err("bad payload encoding"))?;
    let sig = URL_SAFE_NO_PAD
        .decode(s)
        .map_err(|_| PyValueError::new_err("bad signature encoding"))?;
    let pk: [u8; 32] = public_key
        .try_into()
        .map_err(|_| PyValueError::new_err("public key must be 32 bytes"))?;
    let vk =
        VerifyingKey::from_bytes(&pk).map_err(|_| PyValueError::new_err("invalid public key"))?;
    let sig: [u8; 64] = sig
        .as_slice()
        .try_into()
        .map_err(|_| PyValueError::new_err("signature must be 64 bytes"))?;
    vk.verify(&payload, &Signature::from_bytes(&sig))
        .map_err(|_| PyValueError::new_err("signature invalid"))?;
    let v: serde_json::Value = serde_json::from_slice(&payload)
        .map_err(|_| PyValueError::new_err("payload is not JSON"))?;
    if let Some(nbf) = v.get("nbf").and_then(|x| x.as_i64()) {
        if now < nbf {
            return Err(PyValueError::new_err("license not yet valid"));
        }
    }
    match v.get("exp").and_then(|x| x.as_i64()) {
        Some(exp) if now >= exp => return Err(PyValueError::new_err("license expired")),
        None => return Err(PyValueError::new_err("license has no expiry")),
        _ => {}
    }
    String::from_utf8(payload).map_err(|_| PyValueError::new_err("payload not utf-8"))
}
