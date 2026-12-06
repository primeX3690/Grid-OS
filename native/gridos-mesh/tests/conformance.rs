//! Conformance with the Python mesh (golden vectors from tools/native_conformance.py).
use ed25519_dalek::SigningKey;
use gridos_mesh::{batch, ingress, replay, tx};
use serde_json::Value;
use std::path::PathBuf;

fn load(name: &str) -> Value {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../conformance")
        .join(format!("{name}.json"));
    serde_json::from_slice(
        &std::fs::read(&p)
            .unwrap_or_else(|e| panic!("{}: {e} (run tools/native_conformance.py)", p.display())),
    )
    .unwrap()
}
fn hex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}
fn key32(s: &str) -> [u8; 32] {
    hex(s).try_into().unwrap()
}

#[test]
fn replay_window_matches_python() {
    let v = load("replay");
    let mut n = 0;
    let mut by = [0usize; 4];
    for (ci, c) in v["cases"].as_array().unwrap().iter().enumerate() {
        let mut w = replay::ReplayWindow::new(c["size"].as_u64().unwrap() as usize);
        for (oi, op) in c["ops"].as_array().unwrap().iter().enumerate() {
            let seq = op["seq"].as_i64().unwrap();
            let got = w.check(seq);
            assert_eq!(
                got.as_str(),
                op["check"].as_str().unwrap(),
                "case {ci} op {oi} seq {seq}"
            );
            by[got as usize] += 1;
            if got == replay::Check::Ok {
                w.accept(seq as u64);
            }
            n += 1;
        }
    }
    assert!(
        n > 10_000 && by.iter().all(|&x| x > 50),
        "vectors must hit ok/stale/replay/invalid: {by:?}"
    );
}

#[test]
fn merkle_batches_are_byte_identical_and_verify() {
    let v = load("batch");
    for c in v["cases"].as_array().unwrap() {
        let sk = SigningKey::from_bytes(&key32(c["seed"].as_str().unwrap()));
        let public = key32(c["public"].as_str().unwrap());
        assert_eq!(sk.verifying_key().to_bytes(), public, "key derivation");
        let bodies: Vec<Vec<u8>> = c["bodies"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| hex(b.as_str().unwrap()))
            .collect();
        let want: Vec<Vec<u8>> = c["sigfields"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| hex(b.as_str().unwrap()))
            .collect();
        assert_eq!(
            batch::seal_batch(&sk, &bodies),
            want,
            "sealed batch of {} must equal the Python bytes",
            bodies.len()
        );
        let mut cache = batch::RootCache::new();
        let mut performed = 0;
        for (b, f) in bodies.iter().zip(&want) {
            let (ok, p) = batch::verify_batch_sig(&public, f, b, &mut cache);
            assert!(ok);
            performed += p as usize;
        }
        assert_eq!(performed, 1, "one signature check per batch");
    }
    for t in v["tamper"].as_array().unwrap() {
        let (ok, p) = batch::verify_batch_sig(
            &key32(t["public"].as_str().unwrap()),
            &hex(t["sigfield"].as_str().unwrap()),
            &hex(t["body"].as_str().unwrap()),
            &mut batch::RootCache::new(),
        );
        assert_eq!(
            (ok, p),
            (
                t["valid"].as_bool().unwrap(),
                t["performed"].as_bool().unwrap()
            ),
            "tamper kind {}",
            t["kind"]
        );
        assert!(!ok);
    }
}

#[test]
fn transactions_match_python() {
    let v = load("tx");
    let (mut good, mut bad) = (0, 0);
    for (i, c) in v["cases"].as_array().unwrap().iter().enumerate() {
        let r = tx::check(
            &hex(c["body"].as_str().unwrap()),
            &key32(c["public"].as_str().unwrap()),
            &hex(c["sig"].as_str().unwrap()),
            c["tx_id"].as_str().unwrap(),
        );
        assert_eq!(
            r.id_ok,
            c["id_ok"].as_bool().unwrap(),
            "tx {i} id ({})",
            c["mutate"]
        );
        assert_eq!(
            r.sig_ok,
            c["sig_ok"].as_bool().unwrap(),
            "tx {i} sig ({})",
            c["mutate"]
        );
        if r.id_ok && r.sig_ok {
            good += 1
        } else {
            bad += 1
        }
    }
    assert!(good > 10 && bad > 10);
}

#[test]
fn ingress_pipeline_rejects_replays_forgeries_and_accepts_batches() {
    let sk = SigningKey::from_bytes(&[7u8; 32]);
    let public = sk.verifying_key().to_bytes();
    let mut v = ingress::Verifier::new(64);
    v.register("n1", public);
    let bodies: Vec<Vec<u8>> = (0..9u8).map(|i| vec![i; 30 + i as usize]).collect();
    let sigs = batch::seal_batch(&sk, &bodies);
    for (i, (b, s)) in bodies.iter().zip(&sigs).enumerate() {
        assert_eq!(
            v.ingest("n1", i as u64 + 1, b, s, &tx::tx_id(b, &public)),
            ingress::Verdict::Accepted
        );
    }
    assert_eq!(
        v.stats.sigs_verified, 1,
        "nine transactions, one signature check"
    );
    assert_eq!(
        v.ingest(
            "n1",
            3,
            &bodies[2],
            &sigs[2],
            &tx::tx_id(&bodies[2], &public)
        ),
        ingress::Verdict::Replay
    );
    let b = b"plain".to_vec();
    let s = tx::sign(&sk, &b);
    assert_eq!(v.ingest("n1", 10, &b, &s, "0000"), ingress::Verdict::BadId);
    let mut forged = s;
    forged[0] ^= 1;
    assert_eq!(
        v.ingest("n1", 10, &b, &forged, &tx::tx_id(&b, &public)),
        ingress::Verdict::BadSig
    );
    assert_eq!(
        v.ingest("n1", 10, &b, &s, &tx::tx_id(&b, &public)),
        ingress::Verdict::Accepted,
        "a rejected frame must not burn its sequence number"
    );
    assert_eq!(
        v.ingest("ghost", 1, &b, &s, "x"),
        ingress::Verdict::UnknownIssuer
    );
}
