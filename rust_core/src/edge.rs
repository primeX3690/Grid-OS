//! Edge ingestion: a bounded ring buffer with duplicate suppression and a crash-safe store-and-forward journal for
//! unreliable cellular / rural links. Records are length+CRC32 framed; a torn tail from power loss is detected and truncated.
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use std::collections::{HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// Bounded FIFO of (seq, ts, key, value). Exact duplicates of (key, ts, value) are dropped; on overflow the OLDEST sample is
/// evicted (newest data wins) and counted. `seq` is a strictly increasing counter so downstream can detect gaps.
#[pyclass]
pub struct EdgeRing {
    cap: usize,
    q: VecDeque<(u64, f64, String, f64)>,
    seen: HashSet<(String, u64, u64)>,
    order: VecDeque<(String, u64, u64)>,
    seq: u64,
    #[pyo3(get)]
    dropped_dup: u64,
    #[pyo3(get)]
    evicted: u64,
}

#[pymethods]
impl EdgeRing {
    #[new]
    fn new(capacity: usize) -> PyResult<Self> {
        if capacity == 0 {
            return Err(PyValueError::new_err("capacity must be > 0"));
        }
        Ok(Self {
            cap: capacity,
            q: VecDeque::new(),
            seen: HashSet::new(),
            order: VecDeque::new(),
            seq: 0,
            dropped_dup: 0,
            evicted: 0,
        })
    }
    /// Returns the assigned sequence number, or None if it was a duplicate.
    fn push(&mut self, key: &str, ts: f64, value: f64) -> Option<u64> {
        let id = (key.to_string(), ts.to_bits(), value.to_bits());
        if self.seen.contains(&id) {
            self.dropped_dup += 1;
            return None;
        }
        if self.q.len() == self.cap {
            self.q.pop_front();
            self.evicted += 1;
        }
        self.seen.insert(id.clone());
        self.order.push_back(id);
        while self.order.len() > self.cap * 2 {
            if let Some(o) = self.order.pop_front() {
                self.seen.remove(&o);
            }
        }
        self.seq += 1;
        self.q.push_back((self.seq, ts, key.to_string(), value));
        Some(self.seq)
    }
    fn drain(&mut self, max: usize) -> Vec<(u64, f64, String, f64)> {
        let n = max.min(self.q.len());
        self.q.drain(..n).collect()
    }
    fn __len__(&self) -> usize {
        self.q.len()
    }
}

/// Append-only journal. `append` returns the record's sequence number; `unacked` replays everything after the last `ack`.
#[pyclass]
pub struct StoreForward {
    path: String,
    f: File,
    next_seq: u64,
    acked: u64,
    #[pyo3(get)]
    truncated_tail_bytes: u64,
}

fn io(e: std::io::Error) -> PyErr {
    PyIOError::new_err(e.to_string())
}

#[pymethods]
impl StoreForward {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let mut f = OpenOptions::new()
            .read(true)
            .append(true)
            .create(true)
            .open(path)
            .map_err(io)?;
        let mut data = Vec::new();
        f.seek(SeekFrom::Start(0)).map_err(io)?;
        f.read_to_end(&mut data).map_err(io)?;
        let (mut o, mut seq) = (0usize, 0u64);
        while data.len() - o >= 16 {
            let len = u32::from_le_bytes(data[o + 8..o + 12].try_into().unwrap()) as usize;
            let crc = u32::from_le_bytes(data[o + 12..o + 16].try_into().unwrap());
            if data.len() - o - 16 < len || crc32(&data[o + 16..o + 16 + len]) != crc {
                break;
            }
            seq = u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
            o += 16 + len;
        }
        let torn = (data.len() - o) as u64;
        if torn > 0 {
            f.set_len(o as u64).map_err(io)?;
        }
        let acked = std::fs::read_to_string(format!("{path}.ack"))
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        Ok(Self {
            path: path.to_string(),
            f,
            next_seq: seq + 1,
            acked,
            truncated_tail_bytes: torn,
        })
    }
    fn append(&mut self, payload: &[u8], sync: bool) -> PyResult<u64> {
        let seq = self.next_seq;
        let mut rec = Vec::with_capacity(16 + payload.len());
        rec.extend_from_slice(&seq.to_le_bytes());
        rec.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        rec.extend_from_slice(&crc32(payload).to_le_bytes());
        rec.extend_from_slice(payload);
        self.f.write_all(&rec).map_err(io)?;
        if sync {
            self.f.sync_data().map_err(io)?;
        }
        self.next_seq += 1;
        Ok(seq)
    }
    fn unacked(&mut self, max: usize) -> PyResult<Vec<(u64, Vec<u8>)>> {
        let mut data = Vec::new();
        self.f.seek(SeekFrom::Start(0)).map_err(io)?;
        self.f.read_to_end(&mut data).map_err(io)?;
        let (mut o, mut out) = (0usize, Vec::new());
        while data.len() - o >= 16 && out.len() < max {
            let seq = u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
            let len = u32::from_le_bytes(data[o + 8..o + 12].try_into().unwrap()) as usize;
            if data.len() - o - 16 < len {
                break;
            }
            if seq > self.acked {
                out.push((seq, data[o + 16..o + 16 + len].to_vec()));
            }
            o += 16 + len;
        }
        Ok(out)
    }
    /// Mark everything up to and including `seq` as delivered (persisted, so it survives a restart).
    fn ack(&mut self, seq: u64) -> PyResult<()> {
        if seq > self.acked {
            self.acked = seq;
            std::fs::write(format!("{}.ack", self.path), self.acked.to_string()).map_err(io)?;
        }
        Ok(())
    }
    #[getter]
    fn pending(&self) -> u64 {
        (self.next_seq - 1).saturating_sub(self.acked)
    }
}
