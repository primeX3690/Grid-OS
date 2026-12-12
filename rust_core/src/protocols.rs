//! Deterministic, allocation-light protocol framers/parsers: Modbus-TCP, IEC 60870-5-104, DNP3 link layer,
//! IEEE C37.118.2 data frames and DLMS/COSEM A-XDR data. Every parser is bounds-checked and returns an error
//! (never panics) on truncated or corrupt input, so it is safe to put in front of untrusted field traffic.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};

fn err<T>(m: &str) -> PyResult<T> {
    Err(PyValueError::new_err(m.to_string()))
}

// ---------------------------------------------------------------- Modbus TCP
/// Split a byte stream into Modbus-TCP ADUs. Returns ([(tid, unit, fc, data)], bytes_consumed).
/// Frames with protocol id != 0 or a length field outside 2..=254 are a framing error.
#[pyfunction]
pub fn modbus_decode_frames(buf: &[u8]) -> PyResult<(Vec<(u16, u8, u8, Vec<u8>)>, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while buf.len() - i >= 8 {
        let tid = u16::from_be_bytes([buf[i], buf[i + 1]]);
        let pid = u16::from_be_bytes([buf[i + 2], buf[i + 3]]);
        let len = u16::from_be_bytes([buf[i + 4], buf[i + 5]]) as usize;
        if pid != 0 || !(2..=254).contains(&len) {
            return err("modbus framing error");
        }
        if buf.len() - i < 6 + len {
            break;
        }
        out.push((
            tid,
            buf[i + 6],
            buf[i + 7],
            buf[i + 8..i + 6 + len].to_vec(),
        ));
        i += 6 + len;
    }
    Ok((out, i))
}

#[pyfunction]
pub fn modbus_encode(tid: u16, unit: u8, fc: u8, data: &[u8]) -> PyResult<Vec<u8>> {
    if data.len() > 252 {
        return err("modbus PDU too long");
    }
    let mut v = Vec::with_capacity(8 + data.len());
    v.extend_from_slice(&tid.to_be_bytes());
    v.extend_from_slice(&[0, 0]);
    v.extend_from_slice(&((data.len() + 2) as u16).to_be_bytes());
    v.push(unit);
    v.push(fc);
    v.extend_from_slice(data);
    Ok(v)
}

/// Register values of a read-holding/input-registers response body (byte-count + data). Exception responses (fc>=0x80) raise.
#[pyfunction]
pub fn modbus_registers(fc: u8, data: &[u8]) -> PyResult<Vec<u16>> {
    if fc & 0x80 != 0 {
        return err(&format!(
            "modbus exception {}",
            data.first().copied().unwrap_or(0)
        ));
    }
    if data.is_empty() || data[0] as usize != data.len() - 1 || data.len() % 2 == 0 {
        return err("bad modbus register body");
    }
    Ok(data[1..]
        .chunks(2)
        .map(|c| u16::from_be_bytes([c[0], c[1]]))
        .collect())
}

// ---------------------------------------------------------------- IEC 104
/// Split a stream into APDUs (0x68, len, 4 control octets, ASDU). Returns (frames, consumed). Skips noise before 0x68.
#[pyfunction]
pub fn iec104_split(py: Python<'_>, buf: &[u8]) -> PyResult<(Py<PyList>, usize)> {
    let list = PyList::empty(py);
    let mut i = 0usize;
    while i < buf.len() {
        if buf[i] != 0x68 {
            i += 1;
            continue;
        }
        if buf.len() - i < 2 {
            break;
        }
        let l = buf[i + 1] as usize;
        if l < 4 {
            i += 1;
            continue;
        }
        if buf.len() - i < 2 + l {
            break;
        }
        list.append(PyBytes::new(py, &buf[i..i + 2 + l]))?;
        i += 2 + l;
    }
    Ok((list.unbind(), i))
}

/// APCI: ("I", send_seq, recv_seq) | ("S", 0, recv_seq) | ("U", control_octet, 0).
#[pyfunction]
pub fn iec104_apci(frame: &[u8]) -> PyResult<(String, u32, u32)> {
    if frame.len() < 6 || frame[0] != 0x68 || frame[1] as usize != frame.len() - 2 {
        return err("bad 104 APDU");
    }
    let c = &frame[2..6];
    if c[0] & 1 == 0 {
        Ok((
            "I".into(),
            ((c[0] as u32) >> 1) | ((c[1] as u32) << 7),
            ((c[2] as u32) >> 1) | ((c[3] as u32) << 7),
        ))
    } else if c[0] & 3 == 1 {
        Ok(("S".into(), 0, ((c[2] as u32) >> 1) | ((c[3] as u32) << 7)))
    } else {
        Ok(("U".into(), c[0] as u32, 0))
    }
}

/// Decode the ASDU of an I-frame for the monitor types 1,3,9,11,13 (+time-tagged 30,31,34,35,36).
/// Returns (type_id, cot, common_address, [(ioa, value, quality_octet)]).
#[pyfunction]
pub fn iec104_asdu(frame: &[u8]) -> PyResult<(u8, u8, u16, Vec<(u32, f64, u8)>)> {
    if frame.len() < 12
        || frame[0] != 0x68
        || frame[1] as usize != frame.len() - 2
        || frame[2] & 1 != 0
    {
        return err("not an I-frame");
    }
    let a = &frame[6..];
    let (tid, vsq, cot, ca) = (a[0], a[1], a[2] & 0x3F, u16::from_le_bytes([a[4], a[5]]));
    let (sq, n) = (vsq & 0x80 != 0, (vsq & 0x7F) as usize);
    let (vlen, tlen) = match tid {
        1 | 30 => (1usize, 0usize),
        3 | 31 => (1, 0),
        9 | 34 => (3, 0),
        11 | 35 => (3, 0),
        13 | 36 => (5, 0),
        _ => return err("unsupported ASDU type"),
    };
    let tag = if tid >= 30 { 7 } else { tlen };
    let body = &frame[12..];
    let need = if sq {
        3 + n * (vlen + tag)
    } else {
        n * (3 + vlen + tag)
    };
    if body.len() < need {
        return err("truncated ASDU");
    }
    let mut o = 0usize;
    let mut out = Vec::with_capacity(n);
    let mut ioa = 0u32;
    for k in 0..n {
        if !sq || k == 0 {
            ioa = body[o] as u32 | (body[o + 1] as u32) << 8 | (body[o + 2] as u32) << 16;
            o += 3;
        } else {
            ioa += 1;
        }
        let b = &body[o..];
        let (val, q) = match tid {
            1 | 30 => ((b[0] & 1) as f64, b[0] & 0xF0),
            3 | 31 => ((b[0] & 3) as f64, b[0] & 0xF0),
            9 | 34 => (i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0, b[2]),
            11 | 35 => (i16::from_le_bytes([b[0], b[1]]) as f64, b[2]),
            _ => (f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64, b[4]),
        };
        out.push((ioa, val, q));
        o += vlen + tag;
    }
    Ok((tid, cot, ca, out))
}

// ---------------------------------------------------------------- DNP3 link layer
fn crc_dnp_table() -> [u16; 256] {
    let mut t = [0u16; 256];
    for i in 0..256u16 {
        let mut c = i;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xA6BC
            } else {
                c >> 1
            };
        }
        t[i as usize] = c;
    }
    t
}

fn dnp_crc(data: &[u8], t: &[u16; 256]) -> u16 {
    let mut c: u16 = 0;
    for &b in data {
        c = (c >> 8) ^ t[((c ^ b as u16) & 0xFF) as usize];
    }
    !c
}

#[pyfunction]
pub fn dnp3_crc(data: &[u8]) -> u16 {
    dnp_crc(data, &crc_dnp_table())
}

/// Parse one DNP3 link frame at the start of `buf`: (ctrl, dest, src, user_data, consumed). Verifies header and every block CRC.
#[pyfunction]
pub fn dnp3_parse_link(buf: &[u8]) -> PyResult<(u8, u16, u16, Vec<u8>, usize)> {
    if buf.len() < 10 {
        return err("short");
    }
    if buf[0] != 0x05 || buf[1] != 0x64 {
        return err("bad start");
    }
    let t = crc_dnp_table();
    if dnp_crc(&buf[0..8], &t) != u16::from_le_bytes([buf[8], buf[9]]) {
        return err("header crc");
    }
    let len = buf[2] as usize;
    if len < 5 {
        return err("bad length");
    }
    let mut remaining = len - 5;
    let mut o = 10usize;
    let mut user = Vec::with_capacity(remaining);
    while remaining > 0 {
        let n = remaining.min(16);
        if buf.len() < o + n + 2 {
            return err("short");
        }
        if dnp_crc(&buf[o..o + n], &t) != u16::from_le_bytes([buf[o + n], buf[o + n + 1]]) {
            return err("data crc");
        }
        user.extend_from_slice(&buf[o..o + n]);
        o += n + 2;
        remaining -= n;
    }
    Ok((
        buf[3],
        u16::from_le_bytes([buf[4], buf[5]]),
        u16::from_le_bytes([buf[6], buf[7]]),
        user,
        o,
    ))
}

// ---------------------------------------------------------------- IEEE C37.118.2 data frame
fn crc_ccitt(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 {
                (crc << 1) ^ 0x1021
            } else {
                crc << 1
            };
        }
    }
    crc
}

#[pyfunction]
pub fn c37118_crc(data: &[u8]) -> u16 {
    crc_ccitt(data)
}

/// Decode a data frame (sync 0xAA01) given the channel layout from the config frame.
/// Returns (idcode, soc, fracsec24, time_quality, stat, [(a,b)] phasors, freq, dfreq, analogs, digitals).
/// `phasor_float`/`polar` select float vs int16 and polar vs rectangular; `freq_float` selects float vs int16 (mHz) FREQ/DFREQ.
#[pyfunction]
#[pyo3(signature = (frame, n_phasors, n_analogs, n_digitals, phasor_float=true, polar=true, freq_float=true))]
pub fn c37118_data(
    frame: &[u8],
    n_phasors: usize,
    n_analogs: usize,
    n_digitals: usize,
    phasor_float: bool,
    polar: bool,
    freq_float: bool,
) -> PyResult<(
    u16,
    u32,
    u32,
    u8,
    u16,
    Vec<(f64, f64)>,
    f64,
    f64,
    Vec<f64>,
    Vec<u16>,
)> {
    if frame.len() < 18 || frame[0] != 0xAA || (frame[1] >> 4) & 7 != 0 {
        return err("not a data frame");
    }
    if u16::from_be_bytes([frame[2], frame[3]]) as usize != frame.len() {
        return err("frame size mismatch");
    }
    let n = frame.len();
    if crc_ccitt(&frame[..n - 2]) != u16::from_be_bytes([frame[n - 2], frame[n - 1]]) {
        return err("crc mismatch");
    }
    let be16 = |o: usize| u16::from_be_bytes([frame[o], frame[o + 1]]);
    let bef =
        |o: usize| f32::from_be_bytes([frame[o], frame[o + 1], frame[o + 2], frame[o + 3]]) as f64;
    let (idc, soc) = (
        be16(4),
        u32::from_be_bytes([frame[6], frame[7], frame[8], frame[9]]),
    );
    let fr = u32::from_be_bytes([frame[10], frame[11], frame[12], frame[13]]);
    let stat = be16(14);
    let (pw, fw) = (
        if phasor_float { 8 } else { 4 },
        if freq_float { 8 } else { 4 },
    );
    if 16 + n_phasors * pw + fw + n_analogs * 4 + n_digitals * 2 + 2 != n {
        return err("data frame does not match configuration");
    }
    let mut o = 16;
    let mut ph = Vec::with_capacity(n_phasors);
    for _ in 0..n_phasors {
        if phasor_float {
            ph.push((bef(o), bef(o + 4)));
        } else {
            let (a, b) = (be16(o) as i16 as f64, be16(o + 2) as i16 as f64);
            ph.push(if polar { (a, b / 10000.0) } else { (a, b) });
        }
        o += pw;
    }
    let (f, d) = if freq_float {
        (bef(o), bef(o + 4))
    } else {
        (
            be16(o) as i16 as f64 / 1000.0,
            be16(o + 2) as i16 as f64 / 100.0,
        )
    };
    o += fw;
    let mut an = Vec::with_capacity(n_analogs);
    for _ in 0..n_analogs {
        an.push(bef(o));
        o += 4;
    }
    let mut dg = Vec::with_capacity(n_digitals);
    for _ in 0..n_digitals {
        dg.push(be16(o));
        o += 2;
    }
    Ok((
        idc,
        soc,
        fr & 0xFF_FFFF,
        ((fr >> 24) & 0x0F) as u8,
        stat,
        ph,
        f,
        d,
        an,
        dg,
    ))
}

// ---------------------------------------------------------------- DLMS/COSEM A-XDR data
fn dlms_one(py: Python<'_>, b: &[u8], depth: usize) -> PyResult<(PyObject, usize)> {
    if depth > 16 {
        return err("dlms nesting too deep");
    }
    if b.is_empty() {
        return err("dlms truncated");
    }
    let need = |n: usize| -> PyResult<()> {
        if b.len() < 1 + n {
            err("dlms truncated")
        } else {
            Ok(())
        }
    };
    let len_at = |o: usize| -> PyResult<(usize, usize)> {
        if b.len() <= o {
            return err("dlms truncated");
        }
        let f = b[o];
        if f < 0x80 {
            Ok((f as usize, 1))
        } else {
            let k = (f & 0x7F) as usize;
            if k == 0 || k > 2 || b.len() < o + 1 + k {
                return err("dlms bad length");
            }
            Ok((
                b[o + 1..o + 1 + k]
                    .iter()
                    .fold(0usize, |a, &x| a << 8 | x as usize),
                1 + k,
            ))
        }
    };
    let t = b[0];
    Ok(match t {
        0x00 => (py.None(), 1),
        0x03 => {
            need(1)?;
            (
                (b[1] != 0)
                    .into_pyobject(py)?
                    .to_owned()
                    .into_any()
                    .unbind(),
                2,
            )
        }
        0x0F => {
            need(1)?;
            ((b[1] as i8).into_pyobject(py)?.into_any().unbind(), 2)
        }
        0x11 | 0x16 => {
            need(1)?;
            (b[1].into_pyobject(py)?.into_any().unbind(), 2)
        }
        0x10 => {
            need(2)?;
            (
                i16::from_be_bytes([b[1], b[2]])
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                3,
            )
        }
        0x12 => {
            need(2)?;
            (
                u16::from_be_bytes([b[1], b[2]])
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                3,
            )
        }
        0x05 => {
            need(4)?;
            (
                i32::from_be_bytes([b[1], b[2], b[3], b[4]])
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                5,
            )
        }
        0x06 => {
            need(4)?;
            (
                u32::from_be_bytes([b[1], b[2], b[3], b[4]])
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                5,
            )
        }
        0x14 => {
            need(8)?;
            (
                i64::from_be_bytes(b[1..9].try_into().unwrap())
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                9,
            )
        }
        0x15 => {
            need(8)?;
            (
                u64::from_be_bytes(b[1..9].try_into().unwrap())
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                9,
            )
        }
        0x17 => {
            need(4)?;
            (
                f32::from_be_bytes([b[1], b[2], b[3], b[4]])
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                5,
            )
        }
        0x18 => {
            need(8)?;
            (
                f64::from_be_bytes(b[1..9].try_into().unwrap())
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
                9,
            )
        }
        0x09 | 0x0A => {
            let (n, k) = len_at(1)?;
            if b.len() < 1 + k + n {
                return err("dlms truncated");
            }
            let s = &b[1 + k..1 + k + n];
            let o: PyObject = if t == 0x09 {
                PyBytes::new(py, s).into_any().unbind()
            } else {
                String::from_utf8_lossy(s)
                    .into_owned()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()
            };
            (o, 1 + k + n)
        }
        0x01 | 0x02 => {
            let (n, k) = len_at(1)?;
            let mut o = 1 + k;
            let list = PyList::empty(py);
            for _ in 0..n {
                let (v, used) = dlms_one(py, &b[o..], depth + 1)?;
                list.append(v)?;
                o += used;
            }
            (list.into_any().unbind(), o)
        }
        _ => return err(&format!("unsupported DLMS data tag {:#04x}", t)),
    })
}

/// Decode one DLMS/COSEM A-XDR `Data` value into Python (None/bool/int/float/bytes/str/list). Returns (value, bytes_used).
#[pyfunction]
pub fn dlms_decode_data(py: Python<'_>, data: &[u8]) -> PyResult<(PyObject, usize)> {
    dlms_one(py, data, 0)
}
