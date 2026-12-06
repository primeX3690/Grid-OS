//! Merkle signature batching (port of `l2_mesh/batch.py`). Byte-identical sigfields: Ed25519 is deterministic and the layout is
//! `"BATCH1" | n u32 | path-len u8 | root 32 | root-signature 64 | path-len x (side u8 | sibling 32)`.

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use sha3::{Digest, Sha3_256};
use std::collections::HashSet;

pub const DOMAIN: &[u8] = b"gridos-batch-v1";
pub const MAGIC: &[u8; 6] = b"BATCH1";
pub type Hash = [u8; 32];

fn h(prefix: u8, parts: &[&[u8]]) -> Hash {
    let mut d = Sha3_256::new();
    d.update([prefix]);
    for p in parts {
        d.update(p);
    }
    d.finalize().into()
}

pub fn leaf(body: &[u8]) -> Hash {
    h(0x00, &[body])
}

pub fn merkle_levels(leaves: Vec<Hash>) -> Vec<Vec<Hash>> {
    let mut lv = vec![leaves];
    while lv.last().unwrap().len() > 1 {
        let cur = lv.last().unwrap();
        let mut nxt = Vec::with_capacity(cur.len().div_ceil(2));
        for i in (0..cur.len()).step_by(2) {
            nxt.push(if i + 1 < cur.len() {
                h(0x01, &[&cur[i], &cur[i + 1]])
            } else {
                cur[i]
            }); // an odd node is promoted unchanged
        }
        lv.push(nxt);
    }
    lv
}

pub fn proof_for(levels: &[Vec<Hash>], mut idx: usize) -> Vec<(u8, Hash)> {
    let mut path = Vec::new();
    for lv in &levels[..levels.len() - 1] {
        let sib = idx ^ 1;
        if sib < lv.len() {
            path.push(((idx & 1) as u8, lv[sib])); // 1: our node is the right child
        }
        idx /= 2;
    }
    path
}

pub fn root_from(leaf: Hash, path: &[(u8, Hash)]) -> Hash {
    let mut cur = leaf;
    for (side, sib) in path {
        cur = if *side == 1 {
            h(0x01, &[sib, &cur])
        } else {
            h(0x01, &[&cur, sib])
        };
    }
    cur
}

fn signed_message(n: u32, root: &Hash) -> Vec<u8> {
    let mut m = Vec::with_capacity(DOMAIN.len() + 4 + 32);
    m.extend_from_slice(DOMAIN);
    m.extend_from_slice(&n.to_be_bytes());
    m.extend_from_slice(root);
    m
}

/// One signature-field value per body.
pub fn seal_batch(sk: &SigningKey, bodies: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let leaves: Vec<Hash> = bodies.iter().map(|b| leaf(b)).collect();
    let lv = merkle_levels(leaves);
    let root = lv.last().unwrap()[0];
    let n = bodies.len() as u32;
    let rsig = sk.sign(&signed_message(n, &root)).to_bytes();
    (0..bodies.len())
        .map(|i| {
            let path = proof_for(&lv, i);
            let mut f = Vec::with_capacity(107 + 33 * path.len());
            f.extend_from_slice(MAGIC);
            f.extend_from_slice(&n.to_be_bytes());
            f.push(path.len() as u8);
            f.extend_from_slice(&root);
            f.extend_from_slice(&rsig);
            for (s, hh) in path {
                f.push(s);
                f.extend_from_slice(&hh);
            }
            f
        })
        .collect()
}

pub fn is_batch(sigfield: &[u8]) -> bool {
    sigfield.starts_with(MAGIC)
}

/// Cache of batch roots whose signature already verified: `(public key, root, n)`.
pub type RootCache = HashSet<(Hash, Hash, u32)>;

/// `(valid, signature_check_performed)` — the root signature is verified once per `(public, root, n)`.
pub fn verify_batch_sig(
    public: &[u8; 32],
    sigfield: &[u8],
    body: &[u8],
    cache: &mut RootCache,
) -> (bool, bool) {
    if sigfield.len() < 107 {
        return (false, false);
    }
    let n = u32::from_be_bytes([sigfield[6], sigfield[7], sigfield[8], sigfield[9]]);
    let plen = sigfield[10] as usize;
    let root: Hash = sigfield[11..43].try_into().unwrap();
    let rsig = &sigfield[43..107];
    let rest = &sigfield[107..];
    if rest.len() != plen * 33 || n < 1 {
        return (false, false);
    }
    let mut path = Vec::with_capacity(plen);
    for i in 0..plen {
        let side = rest[i * 33];
        if side > 1 {
            return (false, false);
        }
        path.push((
            side,
            <Hash>::try_from(&rest[i * 33 + 1..(i + 1) * 33]).unwrap(),
        ));
    }
    if root_from(leaf(body), &path) != root {
        return (false, false);
    }
    let key = (*public, root, n);
    if cache.contains(&key) {
        return (true, false);
    }
    let ok = match (
        VerifyingKey::from_bytes(public),
        Signature::from_slice(rsig),
    ) {
        (Ok(vk), Ok(sig)) => vk.verify_strict(&signed_message(n, &root), &sig).is_ok(),
        _ => false,
    };
    if ok {
        cache.insert(key);
    }
    (ok, true)
}
