//! Admission pipeline for the mesh data plane: key lookup → replay window → transaction id → signature (plain or Merkle batch) → accept.
//! It does not build the DAG (parents/tips/orphans/pruning stay in Python); it is the per-frame check that has to keep up with the line rate.

use crate::batch::{self, RootCache};
use crate::replay::{Check, ReplayWindow};
use crate::tx;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Accepted,
    UnknownIssuer,
    Replay,
    Stale,
    InvalidSeq,
    BadId,
    BadSig,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Stats {
    pub sigs_verified: u64,
    pub batch_proofs_checked: u64,
    pub accepted: u64,
    pub rejected: u64,
}

pub struct Verifier {
    keys: HashMap<String, [u8; 32]>,
    windows: HashMap<String, ReplayWindow>,
    cache: RootCache,
    window: usize,
    pub stats: Stats,
}

impl Verifier {
    pub fn new(window: usize) -> Self {
        Self {
            keys: HashMap::new(),
            windows: HashMap::new(),
            cache: RootCache::new(),
            window,
            stats: Stats::default(),
        }
    }
    pub fn register(&mut self, issuer: &str, public: [u8; 32]) {
        self.keys.insert(issuer.to_string(), public);
    }

    /// `seq == 0` means "unsequenced" (v0.6 transactions): no replay check, as in the Python ledger.
    pub fn ingest(
        &mut self,
        issuer: &str,
        seq: u64,
        body: &[u8],
        sig: &[u8],
        tx_id: &str,
    ) -> Verdict {
        let v = self.ingest_inner(issuer, seq, body, sig, tx_id);
        if v == Verdict::Accepted {
            self.stats.accepted += 1;
        } else {
            self.stats.rejected += 1;
        }
        v
    }

    fn ingest_inner(
        &mut self,
        issuer: &str,
        seq: u64,
        body: &[u8],
        sig: &[u8],
        tx_id: &str,
    ) -> Verdict {
        let Some(public) = self.keys.get(issuer).copied() else {
            return Verdict::UnknownIssuer;
        };
        if seq >= 1 {
            let w = self
                .windows
                .entry(issuer.to_string())
                .or_insert_with(|| ReplayWindow::new(self.window));
            match w.check(seq as i64) {
                Check::Ok => {}
                Check::Replay => return Verdict::Replay,
                Check::Stale => return Verdict::Stale,
                Check::Invalid => return Verdict::InvalidSeq,
            }
        }
        if tx::tx_id(body, &public) != tx_id {
            return Verdict::BadId;
        }
        let ok = if batch::is_batch(sig) {
            let (ok, performed) = batch::verify_batch_sig(&public, sig, body, &mut self.cache);
            self.stats.batch_proofs_checked += 1;
            self.stats.sigs_verified += performed as u64;
            ok
        } else {
            self.stats.sigs_verified += 1;
            tx::verify_sig(&public, sig, body)
        };
        if !ok {
            return Verdict::BadSig;
        }
        if seq >= 1 {
            self.windows.get_mut(issuer).unwrap().accept(seq); // only a fully verified frame consumes its sequence number
        }
        Verdict::Accepted
    }
}
