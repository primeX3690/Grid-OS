//! Admission-path throughput: `cargo run --release -p gridos-mesh --example bench`.
//! Measures this machine only (no real-time kernel, shared cores): treat the numbers as a lower-effort reference, not a hardware qualification.
use ed25519_dalek::SigningKey;
use gridos_mesh::{batch, ingress::Verifier, tx};
use std::time::Instant;

fn main() {
    let n_tx: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);
    let batch_n = 64usize;
    let sk = SigningKey::from_bytes(&[42u8; 32]);
    let public = sk.verifying_key().to_bytes();
    let bodies: Vec<Vec<u8>> = (0..n_tx)
        .map(|i| {
            format!(
                "{{\"d\":{{\"mw\":{}}},\"i\":\"n1\",\"k\":\"packet\",\"q\":{},\"t\":1.0}}",
                i % 900,
                i + 1
            )
            .into_bytes()
        })
        .collect();
    let ids: Vec<String> = bodies.iter().map(|b| tx::tx_id(b, &public)).collect();

    // plain: one Ed25519 verification per transaction
    let plain: Vec<[u8; 64]> = bodies
        .iter()
        .take(n_tx / 4)
        .map(|b| tx::sign(&sk, b))
        .collect();
    let mut v = Verifier::new(1 << 16);
    v.register("n1", public);
    let t0 = Instant::now();
    for (i, (b, s)) in bodies.iter().zip(&plain).enumerate() {
        assert_eq!(
            v.ingest("n1", i as u64 + 1, b, s, &ids[i]),
            gridos_mesh::ingress::Verdict::Accepted
        );
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "plain Ed25519      : {:>9.0} tx/s  (1 signature check per tx, {} tx, 1 thread)",
        plain.len() as f64 / dt,
        plain.len()
    );

    // batched: one Ed25519 verification per 64 transactions + 6 hashes per tx
    let mut sigs: Vec<Vec<u8>> = Vec::with_capacity(n_tx);
    for chunk in bodies.chunks(batch_n) {
        sigs.extend(batch::seal_batch(&sk, chunk));
    }
    let mut v = Verifier::new(1 << 16);
    v.register("n1", public);
    let t0 = Instant::now();
    for (i, (b, s)) in bodies.iter().zip(&sigs).enumerate() {
        assert_eq!(
            v.ingest("n1", i as u64 + 1, b, s, &ids[i]),
            gridos_mesh::ingress::Verdict::Accepted
        );
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Merkle batch (N=64): {:>9.0} tx/s  ({} signature checks for {} tx, 1 thread)",
        n_tx as f64 / dt,
        v.stats.sigs_verified,
        n_tx
    );

    // replay window alone
    let mut w = gridos_mesh::replay::ReplayWindow::new(1 << 16);
    let t0 = Instant::now();
    let mut ok = 0u64;
    for s in 1..=5_000_000i64 {
        ok += (w.check_and_accept(s) == gridos_mesh::replay::Check::Ok) as u64;
    }
    println!(
        "replay window      : {:>9.0} frames/s ({} accepted)",
        5_000_000.0 / t0.elapsed().as_secs_f64(),
        ok
    );
}
