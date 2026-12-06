//! Sliding-window replay protection (port of `l2_mesh/replay.py`). Same decisions as the Python big-integer bitmap, implemented as a ring bitmap.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    Ok,
    Stale,
    Replay,
    Invalid,
}

impl Check {
    pub fn as_str(self) -> &'static str {
        match self {
            Check::Ok => "ok",
            Check::Stale => "stale",
            Check::Replay => "replay",
            Check::Invalid => "invalid",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ReplayWindow {
    size: u64,
    highest: u64,
    bits: Vec<u64>,
}

impl ReplayWindow {
    pub fn new(size: usize) -> Self {
        assert!(size >= 1, "window must be >= 1");
        Self {
            size: size as u64,
            highest: 0,
            bits: vec![0; size.div_ceil(64)],
        }
    }
    pub fn highest(&self) -> u64 {
        self.highest
    }
    fn get(&self, seq: u64) -> bool {
        let i = (seq % self.size) as usize;
        self.bits[i / 64] >> (i % 64) & 1 == 1
    }
    fn set(&mut self, seq: u64, v: bool) {
        let i = (seq % self.size) as usize;
        if v {
            self.bits[i / 64] |= 1 << (i % 64);
        } else {
            self.bits[i / 64] &= !(1 << (i % 64));
        }
    }

    pub fn check(&self, seq: i64) -> Check {
        if seq <= 0 {
            return Check::Invalid;
        }
        let seq = seq as u64;
        if seq > self.highest {
            return Check::Ok;
        }
        let d = self.highest - seq;
        if d >= self.size {
            Check::Stale
        } else if self.get(seq) {
            Check::Replay
        } else {
            Check::Ok
        }
    }

    /// Record a sequence number that `check` returned `Ok` for.
    pub fn accept(&mut self, seq: u64) {
        if seq > self.highest {
            let shift = seq - self.highest;
            if shift >= self.size {
                self.bits.iter_mut().for_each(|w| *w = 0);
            } else {
                for s in self.highest + 1..=seq {
                    self.set(s, false);
                }
            }
            self.highest = seq;
            self.set(seq, true);
        } else {
            self.set(seq, true);
        }
    }

    /// `check` then `accept` in one call.
    pub fn check_and_accept(&mut self, seq: i64) -> Check {
        let c = self.check(seq);
        if c == Check::Ok {
            self.accept(seq as u64);
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn once_only_and_window_edges() {
        let mut w = ReplayWindow::new(4);
        for s in 1..=10 {
            assert_eq!(w.check_and_accept(s), Check::Ok);
        }
        assert_eq!(w.check(10), Check::Replay);
        assert_eq!(w.check(7), Check::Replay);
        assert_eq!(w.check(6), Check::Stale);
        assert_eq!(w.check(0), Check::Invalid);
        let mut w = ReplayWindow::new(64);
        assert_eq!(w.check_and_accept(100), Check::Ok);
        assert_eq!(w.check_and_accept(50), Check::Ok); // out of order but inside the window
        assert_eq!(w.check(50), Check::Replay);
        assert_eq!(w.check(36), Check::Stale);
    }
}
