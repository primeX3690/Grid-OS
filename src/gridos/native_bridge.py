"""Single entry point for every Rust-accelerated kernel, with a pure-Python fallback for each.

``import gridos_native`` is optional: if the wheel is not built, the same call runs the Python reference implementation
(slower, identical results), so the platform never *requires* a Rust toolchain. ``BACKEND`` says which one is active.
Zero-copy: NumPy arrays are handed to Rust as borrowed slices (``PyReadonlyArray1``); byte buffers are borrowed as ``&[u8]``.
"""
from __future__ import annotations

import base64
import json
import os
import struct
import threading

import numpy as np

from .native import NATIVE_AVAILABLE, extension as _ext

BACKEND = "rust" if NATIVE_AVAILABLE and hasattr(_ext, "license_verify") else "python"


def has(name: str) -> bool:
    """True when the Rust kernel ``name`` is importable. ``GRIDOS_DISABLE_NATIVE=1`` forces every Python fallback (parity tests, debugging)."""
    return NATIVE_AVAILABLE and hasattr(_ext, name) and os.environ.get("GRIDOS_DISABLE_NATIVE", "") != "1"


# ---------------------------------------------------------------- Modbus TCP
def modbus_decode_frames(buf: bytes):
    if has("modbus_decode_frames"):
        return _ext.modbus_decode_frames(bytes(buf))
    out, i = [], 0
    while len(buf) - i >= 8:
        tid, pid, ln = struct.unpack_from(">HHH", buf, i)
        if pid != 0 or not 2 <= ln <= 254:
            raise ValueError("modbus framing error")
        if len(buf) - i < 6 + ln:
            break
        out.append((tid, buf[i + 6], buf[i + 7], bytes(buf[i + 8:i + 6 + ln])))
        i += 6 + ln
    return out, i


def modbus_encode(tid: int, unit: int, fc: int, data: bytes) -> bytes:
    if has("modbus_encode"):
        return bytes(_ext.modbus_encode(tid, unit, fc, bytes(data)))
    if len(data) > 252:
        raise ValueError("modbus PDU too long")
    return struct.pack(">HHHBB", tid, 0, len(data) + 2, unit, fc) + bytes(data)


def modbus_registers(fc: int, data: bytes) -> list:
    if has("modbus_registers"):
        return list(_ext.modbus_registers(fc, bytes(data)))
    if fc & 0x80:
        raise ValueError(f"modbus exception {data[0] if data else 0}")
    if not data or data[0] != len(data) - 1 or len(data) % 2 == 0:
        raise ValueError("bad modbus register body")
    return [struct.unpack_from(">H", data, 1 + 2 * k)[0] for k in range((len(data) - 1) // 2)]


# ---------------------------------------------------------------- DNP3 / C37.118 / DLMS
def dnp3_crc(data: bytes) -> int:
    if has("dnp3_crc"):
        return _ext.dnp3_crc(bytes(data))
    from .l1_twin.dnp3 import crc16
    return crc16(bytes(data))


def dnp3_parse_link(buf: bytes):
    """(ctrl, dest, src, user_data, consumed); raises ValueError on a bad header/data CRC."""
    if has("dnp3_parse_link"):
        return _ext.dnp3_parse_link(bytes(buf))
    from .l1_twin.dnp3 import DnpError, parse_link
    try:
        r = parse_link(bytes(buf))
    except DnpError as e:
        raise ValueError(str(e)) from e
    if r is None:
        raise ValueError("short")
    return r


def c37118_data(frame: bytes, n_phasors: int, n_analogs: int, n_digitals: int, phasor_float=True, polar=True, freq_float=True):
    if has("c37118_data"):
        return _ext.c37118_data(bytes(frame), n_phasors, n_analogs, n_digitals, phasor_float, polar, freq_float)
    from .l1_twin.pmu import PmuConfig, PmuError, decode_data
    if not (phasor_float and polar and freq_float):
        raise NotImplementedError("integer PMU formats need the Rust core")
    cfg = PmuConfig(phasors=tuple(f"P{i}" for i in range(n_phasors)), analogs=tuple(f"A{i}" for i in range(n_analogs)), digitals=n_digitals)
    try:
        d = decode_data(cfg, bytes(frame))
    except (PmuError, struct.error) as e:
        raise ValueError(str(e)) from e
    return (d.idcode, d.soc, d.fracsec, d.time_quality, d.stat, [tuple(p) for p in d.phasors], d.freq_hz, d.rocof_hz_s, list(d.analogs), list(d.digitals))


def dlms_decode_data(data: bytes):
    """One A-XDR Data value -> (python value, bytes used)."""
    if has("dlms_decode_data"):
        return _ext.dlms_decode_data(bytes(data))
    return _dlms_py(bytes(data), 0)


def _dlms_py(b: bytes, depth: int):
    if depth > 16 or not b:
        raise ValueError("dlms truncated or too deep")
    t = b[0]
    fixed = {0x0F: (">b", 1), 0x11: (">B", 1), 0x16: (">B", 1), 0x10: (">h", 2), 0x12: (">H", 2), 0x05: (">i", 4), 0x06: (">I", 4),
             0x14: (">q", 8), 0x15: (">Q", 8), 0x17: (">f", 4), 0x18: (">d", 8)}
    if t == 0:
        return None, 1
    if t == 3:
        return b[1] != 0, 2
    if t in fixed:
        fmt, n = fixed[t]
        if len(b) < 1 + n:
            raise ValueError("dlms truncated")
        v = struct.unpack_from(fmt, b, 1)[0]
        return (float(v) if t in (0x17, 0x18) else v), 1 + n

    def ln(o):
        f = b[o]
        if f < 0x80:
            return f, 1
        k = f & 0x7F
        if k == 0 or k > 2 or len(b) < o + 1 + k:
            raise ValueError("dlms bad length")
        return int.from_bytes(b[o + 1:o + 1 + k], "big"), 1 + k
    if t in (0x09, 0x0A):
        n, k = ln(1)
        if len(b) < 1 + k + n:
            raise ValueError("dlms truncated")
        s = b[1 + k:1 + k + n]
        return (bytes(s) if t == 0x09 else s.decode("utf-8", "replace")), 1 + k + n
    if t in (0x01, 0x02):
        n, k = ln(1)
        o, out = 1 + k, []
        for _ in range(n):
            v, u = _dlms_py(b[o:], depth + 1)
            out.append(v)
            o += u
        return out, o
    raise ValueError(f"unsupported DLMS data tag {t:#04x}")


# ---------------------------------------------------------------- IEEE 738
def ieee738_ampacity(c, ta: float, wind_ms: float, wind_angle_deg: float, sun_wm2: float, tc: float | None = None, elev_m: float = 0.0) -> float:
    """Steady-state ampacity (A) of conductor ``c`` (a ``dlr.Conductor``)."""
    tc = c.t_max_c if tc is None else tc
    if has("ieee738_ampacity"):
        return _ext.ieee738_ampacity(c.d_m, c.r25, c.r75, 25.0, 75.0, c.emissivity, c.absorptivity, tc, ta, wind_ms, wind_angle_deg, sun_wm2, elev_m)
    from .l1_twin import dlr
    qc, qr, qs = dlr.heat_terms(c, tc, ta, wind_ms, sun_wm2, elev_m, wind_angle_deg)
    net = qc + qr - qs
    return 0.0 if net <= 0 else (net / c.r(tc)) ** 0.5


def ieee738_conductor_temp(c, i_a: float, ta: float, wind_ms: float, wind_angle_deg: float, sun_wm2: float, elev_m: float = 0.0) -> float:
    if has("ieee738_conductor_temp"):
        return _ext.ieee738_conductor_temp(c.d_m, c.r25, c.r75, 25.0, 75.0, c.emissivity, c.absorptivity, i_a, ta, wind_ms, wind_angle_deg, sun_wm2, elev_m)
    from .l1_twin import dlr
    lo, hi = ta, ta + 400.0

    def f(tc):
        qc, qr, qs = dlr.heat_terms(c, tc, ta, wind_ms, sun_wm2, elev_m, wind_angle_deg)
        return i_a * i_a * c.r(tc) + qs - qc - qr
    if f(lo + 1e-6) < 0:
        return ta
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- sparse direct solve
def solve_sparse(matrix, rhs: np.ndarray) -> np.ndarray:
    """Solve A x = b for a scipy sparse A. Rust RCM+LU when available, SuperLU otherwise."""
    rhs = np.ascontiguousarray(rhs, dtype=np.float64)
    if has("solve_csr_lu"):
        m = matrix.tocsr()
        try:
            x = np.asarray(_ext.solve_csr_lu(np.ascontiguousarray(m.data, dtype=np.float64), m.indices.astype(np.int64), m.indptr.astype(np.int64), rhs))
            if np.all(np.isfinite(x)):
                return x
        except ValueError:
            pass
    from scipy.sparse.linalg import splu
    return splu(matrix.tocsc()).solve(rhs)


# ---------------------------------------------------------------- Newton-Raphson power flow + WLS state estimation
def _csr_args(matrix) -> tuple:
    """scipy sparse (complex) -> (re, im, indices, indptr) in the layout ``gridos_native`` expects."""
    m = matrix.tocsr()
    m.sum_duplicates()
    d = np.asarray(m.data, dtype=complex)
    return (np.ascontiguousarray(d.real, dtype=np.float64), np.ascontiguousarray(d.imag, dtype=np.float64),
            m.indices.astype(np.int64), m.indptr.astype(np.int64))


def _ints(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.int64).ravel())


def _real_csr(vals, cols, ptr, shape):
    from scipy.sparse import csr_matrix
    return csr_matrix((np.asarray(vals, dtype=float), np.asarray(cols, dtype=np.int64), np.asarray(ptr, dtype=np.int64)), shape=shape)


def nr_jacobian(Y, V: np.ndarray, Sspec: np.ndarray, pv, pq):
    """Sparse NR Jacobian [[J11, J12], [J21, J22]] (CSR) and mismatch F = [dP(pv+pq), dQ(pq)] at V. Rust when built, scipy otherwise."""
    pv, pq = _ints(pv), _ints(pq)
    V = np.asarray(V, dtype=complex); Sspec = np.asarray(Sspec, dtype=complex)
    size = len(pv) + 2 * len(pq)
    if has("nr_jacobian_csr"):
        (vals, cols, ptr), F = _ext.nr_jacobian_csr(_csr_args(Y), V.real.copy(), V.imag.copy(), Sspec.real.copy(), Sspec.imag.copy(), pv, pq)
        return _real_csr(vals, cols, ptr, (size, size)), np.asarray(F, dtype=float)
    from scipy.sparse import bmat, diags
    Y = Y.tocsr()
    pvpq = np.concatenate([pv, pq])
    Ibus = Y @ V
    dV = diags(V); Vn = diags(V / np.abs(V))
    dVm = (dV @ (Y @ Vn).conj() + diags(Ibus).conj() @ Vn).tocsr()
    dVa = (1j * dV @ (diags(Ibus) - Y @ dV).conj()).tocsr()
    J = bmat([[dVa[pvpq][:, pvpq].real, dVm[pvpq][:, pq].real], [dVa[pq][:, pvpq].imag, dVm[pq][:, pq].imag]], format="csr")
    mis = V * np.conj(Ibus) - Sspec
    return J, np.concatenate([mis[pvpq].real, mis[pq].imag])


def nr_solve(Y, Sspec: np.ndarray, V0: np.ndarray, pv, pq, tol: float, max_iter: int):
    """Whole NR inner loop in Rust -> (V, iterations, converged, max_mismatch), or ``None`` when the kernel is not built.

    Raises RuntimeError on a singular Jacobian / divergence (callers map it to their own error type)."""
    if not has("nr_solve_polar"):
        return None
    V0 = np.asarray(V0, dtype=complex); Sspec = np.asarray(Sspec, dtype=complex)
    re, im, it, ok, mis = _ext.nr_solve_polar(_csr_args(Y), Sspec.real.copy(), Sspec.imag.copy(), V0.real.copy(), V0.imag.copy(),
                                              _ints(pv), _ints(pq), float(tol), int(max_iter))
    return np.asarray(re) + 1j * np.asarray(im), int(it), bool(ok), float(mis)


def _se_args(Y, Yf, Yt, f, t, ref: int, kinds, idx):
    return (_csr_args(Y), _csr_args(Yf), _csr_args(Yt), _ints(f), _ints(t), int(ref), _ints(kinds), _ints(idx))


def wls_estimate(Y, Yf, Yt, f, t, ref: int, kinds, idx, z, sigma, max_iter: int = 30, tol: float = 1e-9):
    """Gauss-Newton WLS in Rust -> (V, converged, iterations), or ``None`` when not built. ValueError('unobservable: ...') on a singular gain."""
    if not has("wls_estimate"):
        return None
    re, im, ok, it = _ext.wls_estimate(*_se_args(Y, Yf, Yt, f, t, ref, kinds, idx), np.asarray(z, dtype=float), np.asarray(sigma, dtype=float),
                                       int(max_iter), float(tol))
    return np.asarray(re) + 1j * np.asarray(im), bool(ok), int(it)


def wls_jacobian(Y, Yf, Yt, f, t, ref: int, kinds, idx, V):
    """(h(V), sparse H) in Rust, or ``None`` when not built. H columns: [theta of non-reference buses, |V| of all buses]."""
    if not has("wls_jacobian_csr"):
        return None
    V = np.asarray(V, dtype=complex)
    h, (vals, cols, ptr) = _ext.wls_jacobian_csr(*_se_args(Y, Yf, Yt, f, t, ref, kinds, idx), V.real.copy(), V.imag.copy())
    n = len(V)
    return np.asarray(h, dtype=float), _real_csr(vals, cols, ptr, (len(h), 2 * n - 1))


# ---------------------------------------------------------------- edge ring + store-and-forward
class PyEdgeRing:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        from collections import deque
        self.cap, self.q, self.seen, self.order, self.seq = capacity, deque(), set(), deque(), 0
        self.dropped_dup = self.evicted = 0

    def push(self, key, ts, value):
        ident = (key, float(ts), float(value))
        if ident in self.seen:
            self.dropped_dup += 1
            return None
        if len(self.q) == self.cap:
            self.q.popleft()
            self.evicted += 1
        self.seen.add(ident)
        self.order.append(ident)
        while len(self.order) > 2 * self.cap:
            self.seen.discard(self.order.popleft())
        self.seq += 1
        self.q.append((self.seq, float(ts), key, float(value)))
        return self.seq

    def drain(self, n):
        return [self.q.popleft() for _ in range(min(n, len(self.q)))]

    def __len__(self):
        return len(self.q)


class PyStoreForward:
    """Same on-disk format as the Rust journal (seq u64 | len u32 | crc32 u32 | payload), torn tail truncated on open."""

    def __init__(self, path: str):
        import zlib
        self._crc = zlib.crc32
        self.path = path
        data = open(path, "rb").read() if os.path.exists(path) else b""
        o, seq = 0, 0
        while len(data) - o >= 16:
            s, ln, crc = struct.unpack_from("<QII", data, o)
            if len(data) - o - 16 < ln or self._crc(data[o + 16:o + 16 + ln]) != crc:
                break
            seq, o = s, o + 16 + ln
        self.truncated_tail_bytes = len(data) - o
        if self.truncated_tail_bytes:
            with open(path, "r+b") as f:
                f.truncate(o)
        self.next_seq = seq + 1
        try:
            self.acked = int(open(path + ".ack").read().strip())
        except (OSError, ValueError):
            self.acked = 0
        self._f = open(path, "ab")

    def append(self, payload: bytes, sync: bool = False) -> int:
        seq = self.next_seq
        self._f.write(struct.pack("<QII", seq, len(payload), self._crc(payload)) + payload)
        self._f.flush()
        if sync:
            os.fsync(self._f.fileno())
        self.next_seq += 1
        return seq

    def unacked(self, max: int):
        data = open(self.path, "rb").read()
        o, out = 0, []
        while len(data) - o >= 16 and len(out) < max:
            s, ln, _ = struct.unpack_from("<QII", data, o)
            if len(data) - o - 16 < ln:
                break
            if s > self.acked:
                out.append((s, data[o + 16:o + 16 + ln]))
            o += 16 + ln
        return out

    def ack(self, seq: int) -> None:
        if seq > self.acked:
            self.acked = seq
            open(self.path + ".ack", "w").write(str(seq))

    @property
    def pending(self) -> int:
        return max(0, self.next_seq - 1 - self.acked)


def EdgeRing(capacity: int):
    return _ext.EdgeRing(capacity) if has("EdgeRing") else PyEdgeRing(capacity)


def StoreForward(path: str):
    return _ext.StoreForward(path) if has("StoreForward") else PyStoreForward(path)


# ---------------------------------------------------------------- licence signature
def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def license_verify(token: str, public_key: bytes, now: int) -> dict:
    """Verify an Ed25519 licence token and return its claims. Raises ValueError (bad/expired/not-yet-valid)."""
    if has("license_verify"):
        return json.loads(_ext.license_verify(token, bytes(public_key), int(now)))
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if not token.startswith("GOSL1.") or token.count(".") != 2:
        raise ValueError("bad token layout")
    _, p, s = token.split(".")
    try:
        payload, sig = _b64d(p), _b64d(s)
        Ed25519PublicKey.from_public_bytes(bytes(public_key)).verify(sig, payload)
    except (InvalidSignature, ValueError) as e:
        raise ValueError("signature invalid") from e
    v = json.loads(payload)
    if "nbf" in v and now < int(v["nbf"]):
        raise ValueError("license not yet valid")
    if "exp" not in v:
        raise ValueError("license has no expiry")
    if now >= int(v["exp"]):
        raise ValueError("license expired")
    return v
