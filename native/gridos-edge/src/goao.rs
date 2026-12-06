//! GOAO frame codec and receiver (port of `hil_driver.pack_frame/unpack_frame` and `goao_rx.GoaoReceiver`).
//!
//! Frame (network byte order): `"GOAO" | version u8 | sequence u32 | bits u8 | 16 x i16 | CRC32 u32` = 46 bytes; the CRC covers everything before it.
//! `Receiver::feed` never allocates and never panics: any byte string is classified into a [`Rx`] code.

pub const MAGIC: [u8; 4] = *b"GOAO";
pub const VERSION: u8 = 1;
pub const HDR_LEN: usize = 10;
pub const FRAME_LEN: usize = HDR_LEN + 32 + 4;
pub const CHANNELS: usize = 16;

const fn make_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}
static CRC_TABLE: [u32; 256] = make_table();

/// CRC-32 (IEEE 802.3, reflected) — identical to Python's `zlib.crc32`.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = CRC_TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    BadLen,
    BadCrc,
    BadHdr,
}

pub fn pack_frame(seq: u32, bits: u8, codes: &[i16; CHANNELS]) -> [u8; FRAME_LEN] {
    let mut f = [0u8; FRAME_LEN];
    f[0..4].copy_from_slice(&MAGIC);
    f[4] = VERSION;
    f[5..9].copy_from_slice(&seq.to_be_bytes());
    f[9] = bits;
    for (i, c) in codes.iter().enumerate() {
        f[HDR_LEN + 2 * i..HDR_LEN + 2 * i + 2].copy_from_slice(&c.to_be_bytes());
    }
    let crc = crc32(&f[..FRAME_LEN - 4]);
    f[FRAME_LEN - 4..].copy_from_slice(&crc.to_be_bytes());
    f
}

/// Same check order as the Python reference: length, then CRC, then magic/version.
pub fn unpack_frame(data: &[u8]) -> Result<(u32, u8, [i16; CHANNELS]), FrameError> {
    if data.len() != FRAME_LEN {
        return Err(FrameError::BadLen);
    }
    let (body, tail) = data.split_at(FRAME_LEN - 4);
    let crc = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
    if crc32(body) != crc {
        return Err(FrameError::BadCrc);
    }
    if body[0..4] != MAGIC || body[4] != VERSION {
        return Err(FrameError::BadHdr);
    }
    let seq = u32::from_be_bytes([body[5], body[6], body[7], body[8]]);
    let bits = body[9];
    let mut codes = [0i16; CHANNELS];
    for (i, c) in codes.iter_mut().enumerate() {
        *c = i16::from_be_bytes([body[HDR_LEN + 2 * i], body[HDR_LEN + 2 * i + 1]]);
    }
    Ok((seq, bits, codes))
}

/// Result of feeding one datagram (numeric values equal the Python constants OK..OLD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Rx {
    Ok = 0,
    BadLen = 1,
    BadCrc = 2,
    BadHdr = 3,
    BadBits = 4,
    Dup = 5,
    Old = 6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum State {
    Waiting = 0,
    Live = 1,
    Safe = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Hold,
    Zero,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counters {
    pub frames_ok: u64,
    pub bad_len: u64,
    pub bad_crc: u64,
    pub bad_hdr: u64,
    pub bad_bits: u64,
    pub dup: u64,
    pub old: u64,
    pub gaps: u64,
    pub timeouts: u64,
}

impl Counters {
    /// Same order as `GoaoReceiver.counters()`.
    pub fn as_array(&self) -> [u64; 9] {
        [
            self.frames_ok,
            self.bad_len,
            self.bad_crc,
            self.bad_hdr,
            self.bad_bits,
            self.dup,
            self.old,
            self.gaps,
            self.timeouts,
        ]
    }
}

#[derive(Debug, Clone)]
pub struct Receiver {
    pub bits: u8,
    pub v_range: f64,
    pub policy: Policy,
    pub watchdog_s: f64,
    pub volts: [f64; CHANNELS],
    pub codes: [i16; CHANNELS],
    pub state: State,
    pub last_seq: Option<u32>,
    pub last_rx_s: f64,
    pub counters: Counters,
}

impl Receiver {
    /// `bits` must be 12 or 16.
    pub fn new(
        bits: u8,
        v_range: f64,
        policy: Policy,
        watchdog_s: f64,
    ) -> Result<Self, &'static str> {
        if bits != 12 && bits != 16 {
            return Err("bits must be 12 or 16");
        }
        Ok(Self {
            bits,
            v_range,
            policy,
            watchdog_s,
            volts: [0.0; CHANNELS],
            codes: [0; CHANNELS],
            state: State::Waiting,
            last_seq: None,
            last_rx_s: 0.0,
            counters: Counters::default(),
        })
    }

    /// One received UDP payload. Outputs change only on [`Rx::Ok`].
    pub fn feed(&mut self, data: &[u8], now_s: f64) -> Rx {
        if data.len() != FRAME_LEN {
            self.counters.bad_len += 1;
            return Rx::BadLen;
        }
        let (seq, bits, codes) = match unpack_frame(data) {
            Ok(v) => v,
            Err(FrameError::BadCrc) => {
                self.counters.bad_crc += 1;
                return Rx::BadCrc;
            }
            Err(_) => {
                self.counters.bad_hdr += 1;
                return Rx::BadHdr;
            }
        };
        if bits != self.bits {
            self.counters.bad_bits += 1;
            return Rx::BadBits;
        }
        if let Some(last) = self.last_seq {
            let d = seq.wrapping_sub(last) as i32; // wrap-safe signed distance
            if d == 0 {
                self.counters.dup += 1;
                return Rx::Dup;
            }
            if d < 0 {
                self.counters.old += 1;
                return Rx::Old;
            }
            if d > 1 {
                self.counters.gaps += (d - 1) as u64;
            }
        }
        let half1 = ((1u32 << (self.bits - 1)) - 1) as f64;
        self.codes = codes;
        for (v, &c) in self.volts.iter_mut().zip(codes.iter()) {
            *v = (c as f64 / half1 * self.v_range).clamp(-self.v_range, self.v_range);
        }
        self.last_seq = Some(seq);
        self.last_rx_s = now_s;
        self.state = State::Live;
        self.counters.frames_ok += 1;
        Rx::Ok
    }

    /// Watchdog: LIVE -> SAFE when nothing valid arrived within `watchdog_s`.
    pub fn tick(&mut self, now_s: f64) -> State {
        if self.state == State::Live
            && self.watchdog_s > 0.0
            && now_s - self.last_rx_s > self.watchdog_s
        {
            self.state = State::Safe;
            self.counters.timeouts += 1;
            if self.policy == Policy::Zero {
                self.volts = [0.0; CHANNELS];
                self.codes = [0; CHANNELS];
            }
        }
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn roundtrip_and_rejections() {
        let mut codes = [0i16; 16];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = (i as i16 - 8) * 1000;
        }
        let f = pack_frame(7, 16, &codes);
        assert_eq!(unpack_frame(&f), Ok((7, 16, codes)));
        let mut bad = f;
        bad[12] ^= 1;
        assert_eq!(unpack_frame(&bad), Err(FrameError::BadCrc));
        assert_eq!(unpack_frame(&f[..45]), Err(FrameError::BadLen));
    }

    #[test]
    fn sequence_wraps() {
        let mut rx = Receiver::new(16, 10.0, Policy::Hold, 0.5).unwrap();
        let z = [0i16; 16];
        assert_eq!(rx.feed(&pack_frame(0xFFFF_FFFF, 16, &z), 0.0), Rx::Ok);
        assert_eq!(rx.feed(&pack_frame(0, 16, &z), 0.1), Rx::Ok);
        assert_eq!(rx.feed(&pack_frame(0xFFFF_FFFF, 16, &z), 0.2), Rx::Old);
        assert_eq!(rx.counters.gaps, 0);
    }

    #[test]
    fn watchdog_goes_safe_and_zeroes() {
        let mut rx = Receiver::new(16, 10.0, Policy::Zero, 0.5).unwrap();
        let mut c = [0i16; 16];
        c[0] = 32767;
        rx.feed(&pack_frame(1, 16, &c), 0.0);
        assert!((rx.volts[0] - 10.0).abs() < 1e-12);
        assert_eq!(rx.tick(0.4), State::Live);
        assert_eq!(rx.tick(0.6), State::Safe);
        assert_eq!(rx.volts[0], 0.0);
    }
}
