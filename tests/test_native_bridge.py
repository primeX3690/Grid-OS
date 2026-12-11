"""Rust<->Python FFI bridge: every kernel must agree with its Python reference, and must work when the Rust wheel is absent."""
import os
import struct

import numpy as np
import pytest
import scipy.sparse as sp

from gridos import native_bridge as nb
from gridos.l1_twin import dlr, dnp3, pmu


@pytest.fixture(params=["auto", "python"])
def backend(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(nb, "has", lambda name: False)
    return request.param


def test_modbus_roundtrip_and_framing_errors(backend):
    adu = nb.modbus_encode(7, 1, 3, bytes([4, 0, 1, 0, 2]))
    frames, used = nb.modbus_decode_frames(adu + adu[:5])
    assert frames == [(7, 1, 3, bytes([4, 0, 1, 0, 2]))] and used == len(adu)       # partial 2nd frame left in the buffer
    assert nb.modbus_registers(3, bytes([4, 0, 1, 0, 2])) == [1, 2]
    with pytest.raises(ValueError):
        nb.modbus_registers(0x83, bytes([2]))
    with pytest.raises(ValueError):
        nb.modbus_decode_frames(b"\x00\x01\x00\x07\x00\x03\x01\x03\x00")           # protocol id != 0


def test_dnp3_link_crc(backend):
    assert nb.dnp3_crc(b"123456789") == 0xEA82                                       # published DNP3 CRC check value
    f = dnp3.link_frame(dnp3.ctrl_master(), 10, 1, bytes(range(40)))
    ctrl, dst, src, user, used = nb.dnp3_parse_link(f)
    assert (dst, src, used) == (10, 1, len(f)) and user == bytes(range(40))
    bad = bytearray(f)
    bad[12] ^= 0x55
    with pytest.raises(ValueError):
        nb.dnp3_parse_link(bytes(bad))


def test_c37118_data_frame(backend):
    cfg = pmu.PmuConfig(phasors=("VA", "IA"), analogs=("a",), digitals=1)
    fr = pmu.encode_data(cfg, 1_700_000_000, 500_000, [(1.02, 0.1), (0.9, -0.3)], 49.98, 0.01, [3.0], [5])
    idc, soc, frac, tq, stat, ph, f, rocof, an, dg = nb.c37118_data(fr, 2, 1, 1)
    assert (idc, soc, frac, dg) == (1, 1_700_000_000, 500_000, [5])
    assert ph[0][0] == pytest.approx(1.02, rel=1e-6) and f == pytest.approx(49.98, rel=1e-6)
    corrupt = bytearray(fr)
    corrupt[20] ^= 1
    with pytest.raises(ValueError):
        nb.c37118_data(bytes(corrupt), 2, 1, 1)
    with pytest.raises(ValueError):
        nb.c37118_data(fr, 3, 1, 1)                                                  # layout mismatch


def test_dlms_axdr(backend):
    v, used = nb.dlms_decode_data(bytes([2, 3, 9, 6, 1, 0, 1, 8, 0, 255, 6, 0, 0, 1, 0, 0x16, 5]))
    assert v == [b"\x01\x00\x01\x08\x00\xff", 256, 5] and used == 17
    for bad in (b"", bytes([2, 5, 0]), bytes([9, 200]), bytes([0x99])):
        with pytest.raises(ValueError):
            nb.dlms_decode_data(bad)
    deep = bytes([1, 1] * 40 + [0])
    with pytest.raises(ValueError):
        nb.dlms_decode_data(deep)                                                    # nesting bomb


def test_ieee738_matches_reference_model(backend):
    c = dlr.Conductor()
    for ta, w, s in [(25, 0.6, 1000), (40, 2.0, 900), (55, 0.3, 1100)]:
        assert nb.ieee738_ampacity(c, ta, w, 90.0, s) == pytest.approx(dlr.ampacity(c, ta, w, s), rel=1e-9)
    i = nb.ieee738_ampacity(c, 35.0, 1.0, 90.0, 900.0, tc=80.0)
    assert nb.ieee738_conductor_temp(c, i, 35.0, 1.0, 90.0, 900.0) == pytest.approx(80.0, abs=1e-6)


def test_sparse_lu_large_network_matches_scipy(backend):
    rng = np.random.default_rng(3)
    n = 6000 if backend == "python" else 60_000
    par = np.maximum(0, np.arange(n) - 1 - rng.integers(0, 5, n))
    r = np.r_[np.arange(1, n), par[1:]]; c = np.r_[par[1:], np.arange(1, n)]
    A = sp.coo_matrix((rng.normal(size=r.size), (r, c)), shape=(n, n)).tocsr()
    A = (A + sp.diags(np.abs(A).sum(axis=1).A1 + 1.0)).tocsr()
    b = rng.normal(size=n)
    x = nb.solve_sparse(A, b)
    assert np.abs(A @ x - b).max() < 1e-9
    with pytest.raises(Exception):
        nb.solve_sparse(sp.csr_matrix((3, 3)), np.ones(3))                           # singular


def test_edge_ring_dedup_and_eviction(backend):
    r = nb.EdgeRing(3)
    assert r.push("a", 1.0, 2.0) == 1 and r.push("a", 1.0, 2.0) is None
    for k in range(4):
        r.push("b", float(k), 1.0)
    assert len(r) == 3 and r.evicted == 2 and r.dropped_dup == 1                     # newest data kept
    seqs = [s for s, *_ in r.drain(10)]
    assert seqs == sorted(seqs) and len(set(seqs)) == 3


def test_store_forward_survives_torn_write_and_resumes(backend, tmp_path):
    p = str(tmp_path / "j.bin")
    s = nb.StoreForward(p)
    for i in range(5):
        s.append(b"rec%d" % i, False)
    s.ack(2)
    del s
    with open(p, "ab") as f:
        f.write(b"\x01\x02\x03")                                                      # simulated power loss mid-record
    s2 = nb.StoreForward(p)
    assert s2.truncated_tail_bytes == 3
    assert [q for q, _ in s2.unacked(10)] == [3, 4, 5] and s2.pending == 3
    assert s2.append(b"new", False) == 6                                              # monotonic across restarts


def test_native_and_python_journals_are_byte_compatible(tmp_path):
    p = str(tmp_path / "x.bin")
    a = nb.PyStoreForward(p)
    a.append(b"hello", False)
    del a
    if nb.has("StoreForward"):
        assert nb.StoreForward(p).unacked(5) == [(1, b"hello")]
