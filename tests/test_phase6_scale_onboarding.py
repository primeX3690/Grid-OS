"""Phase 6: dynamic 50/60 Hz, 100k-bus solver, MC frequency turbulence, generic HIL, tag mapping, declarative grid codes, coupled market, crypto suites, onboarding CLI."""
import ast
import hashlib
import math
import os
import shutil
import socket
import struct
import threading
import time

import numpy as np
import pytest
import yaml

from gridos import nominal
from gridos import native_bridge as nb
from gridos.l1_twin import freq_aggregate as FA, freq_turbulence as FT, hil_generic as HG, tagmap as TM
from gridos.l1_twin.pal import Quality
from gridos.l2_mesh import cryptosuite as CS
from gridos.l5_intel import gridcode_yaml as GC, regional_pack as RP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "configs")


# ------------------------------------------------------------------ dynamic frequency
def test_no_hardcoded_nominal_frequency_defaults_in_source():
    names = {"f0", "f_nom", "f_hz", "freq_hz", "fundamental_hz", "f_nominal", "nominal_hz", "fnom"}
    allow = {"regionconf.py", "regions.py", "nominal.py"}
    bad = []
    for dp, _, fs in os.walk(os.path.join(ROOT, "src", "gridos")):
        for fn in fs:
            if not fn.endswith(".py") or fn in allow:
                continue
            tree = ast.parse(open(os.path.join(dp, fn)).read())
            isc = lambda n: isinstance(n, ast.Constant) and isinstance(n.value, float) and n.value in (50.0, 60.0)
            for n in ast.walk(tree):
                if isinstance(n, ast.FunctionDef):
                    a = n.args
                    pos = a.posonlyargs + a.args
                    for arg, d in list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + [(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]:
                        if arg.arg in names and isc(d):
                            bad.append((fn, n.name, arg.arg))
                elif isinstance(n, ast.ClassDef):
                    for st in n.body:
                        if isinstance(st, ast.AnnAssign) and getattr(st.target, "id", "") in names and st.value is not None and isc(st.value):
                            bad.append((fn, n.name, st.target.id))
    assert bad == [], bad


def test_defaults_follow_the_active_region_and_omega_is_derived():
    assert FA.AggregateParams().f0 == 50.0                                  # configs/region.yaml default (INDIA)
    nominal.set_active(60.0, 250.0)
    assert FA.AggregateParams().f0 == 60.0 and nominal.omega() == pytest.approx(2 * math.pi * 60.0) and nominal.base_mva() == 250.0
    nominal.reset()
    assert nominal.nominal_frequency() == 50.0
    with pytest.raises(ValueError):
        nominal.set_active(f_nom=400.0)


def test_region_packs_load_and_are_frequency_consistent(tmp_path):
    for pid in RP.PACKS:
        info = RP.activate_pack(pid)
        d = RP.load_pack(pid)
        assert info["f_nom_hz"] == d["f_nom_hz"] == d["_grid_code"].f_nom_hz and info["omega"] == pytest.approx(2 * math.pi * info["f_nom_hz"])
    assert RP.activate_pack("US_NA")["f_nom_hz"] == 60.0 and RP.activate_pack("MENA_GCC")["f_nom_hz"] == 50.0 and RP.activate_pack("MENA_GCC_60")["f_nom_hz"] == 60.0
    shutil.copytree(CFG, tmp_path / "configs")
    p = tmp_path / "configs" / "regions" / "US_NA.yaml"
    d = yaml.safe_load(p.read_text()); d["f_nom_hz"] = 50.0; p.write_text(yaml.safe_dump(d))
    with pytest.raises(RP.PackError, match="mismatch"):
        RP.activate_pack("US_NA", tmp_path / "configs")                    # a 60 Hz code can never be paired with a 50 Hz pack
    with pytest.raises(RP.PackError):
        RP.load_pack("NOPE")


# ------------------------------------------------------------------ MC turbulence on mixed inertia
def _mix(sg, gfm):
    return [FT.AreaMix(sg_share=sg, gfm_share=gfm) for _ in range(3)]


def test_turbulence_grows_as_synchronous_share_falls_and_gfm_helps():
    kw = dict(runs=40, t_end_s=40.0, dt=0.02, seed=3)
    high = FT.simulate(_mix(0.8, 0.0), **kw)
    low = FT.simulate(_mix(0.2, 0.0), **kw)
    low_gfm = FT.simulate(_mix(0.2, 0.5), **kw)
    assert low["rocof_p99_hz_s"] > 1.5 * high["rocof_p99_hz_s"] and low["std_hz"] > high["std_hz"]
    assert low_gfm["rocof_p99_hz_s"] < 0.8 * low["rocof_p99_hz_s"] and low_gfm["h_eq_s"][0] > low["h_eq_s"][0]
    assert FT.simulate(_mix(0.2, 0.0), **kw)["std_hz"] == low["std_hz"]       # seeded -> reproducible


def test_turbulence_uses_the_region_frequency_and_scales_with_it():
    kw = dict(runs=20, t_end_s=20.0, dt=0.02, seed=1)
    a50, a60 = FT.simulate(_mix(0.3, 0.1), f0=50.0, **kw), FT.simulate(_mix(0.3, 0.1), f0=60.0, **kw)
    assert a60["max_dev_hz"] / a50["max_dev_hz"] == pytest.approx(1.2, rel=0.02)           # same per-unit physics, Hz scale with f0
    nominal.set_active(60.0)
    assert FT.simulate(_mix(0.3, 0.1), **kw)["f0"] == 60.0


# ------------------------------------------------------------------ national-scale solver
def test_large_network_ac_power_flow_converges_with_the_sparse_direct_solver():
    from gridos.l1_twin.powerflow_sparse import ac_power_flow_sparse
    from gridos.l1_twin.synthetic_grid import make_network
    n = 100_000 if nb.has("solve_csr_lu") else 20_000
    t = time.time()
    r = ac_power_flow_sparse(make_network(n), max_iter=15)
    el = time.time() - t
    assert r.converged and r.iterations <= 8 and 0.9 < r.vm.min() and r.vm.max() < 1.1
    assert el < (60 if n == 100_000 else 120), f"{n} buses took {el:.1f}s"


# ------------------------------------------------------------------ generic HIL
def test_canonical_frame_roundtrip_and_corruption():
    f = HG.encode_frame(7, 123456789, [1.5, -2.25, 3e3])
    d = HG.decode_frame(f)
    assert d["seq"] == 7 and d["t_ns"] == 123456789 and d["values"] == pytest.approx([1.5, -2.25, 3000.0])
    for bad in (f[:-1], f + b"\x00", bytes([f[0] ^ 1]) + f[1:], f[:20] + bytes([f[20] ^ 0xFF]) + f[21:]):
        with pytest.raises(HG.FrameError):
            HG.decode_frame(bad)


@pytest.mark.parametrize("name", ["opal_rt", "rtds_gtnet_skt", "typhoon_hil"])
def test_vendor_translators_roundtrip_and_udp_loopback(name):
    prof = HG.PROFILES[name]
    vals = [49.98, -12.5, 0.0, 230.123]
    back = prof.from_vendor(prof.to_vendor(vals))
    assert back == pytest.approx(vals, abs=1e-3 if prof.word == "i32" else 1e-4)
    plant = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); plant.bind(("127.0.0.1", 0)); plant.settimeout(1.0)
    stop = []

    def run():                                                  # the "simulator": returns each value + 1
        while not stop:
            try:
                b, addr = plant.recvfrom(2048)
            except socket.timeout:
                continue
            plant.sendto(prof.to_vendor([x + 1.0 for x in prof.from_vendor(b)]), addr)
    th = threading.Thread(target=run, daemon=True); th.start()
    link = HG.UdpLink(0, ("127.0.0.1", plant.getsockname()[1]), 1.0, operation_mode="CLOSED_LOOP")
    try:
        out = HG.GenericHil(link, prof).exchange(vals)
        assert out == pytest.approx([x + 1 for x in vals], abs=1e-3)
    finally:
        stop.append(1); th.join(2.0); link.close(); plant.close()


def test_translator_rejects_wrong_sizes_and_overflow_and_unknown_profile_keys():
    p = HG.load_profile({"name": "x", "word": "f32", "channels": 3, "header": "ABCD"})
    with pytest.raises(HG.FrameError):
        p.to_vendor([1.0, 2.0])
    with pytest.raises(HG.FrameError):
        p.from_vendor(b"ABCD" + b"\x00" * 7)
    with pytest.raises(HG.FrameError):
        p.from_vendor(b"XXXX" + b"\x00" * 12)
    with pytest.raises(HG.FrameError):
        HG.PROFILES["rtds_gtnet_skt"].to_vendor([3e6])
    with pytest.raises(HG.FrameError):
        HG.load_profile({"name": "x", "bogus": 1})
    g = HG.GenericHil(HG.UdpLink(0, ("127.0.0.1", 9), 0.05, operation_mode="CLOSED_LOOP"), HG.PROFILES["typhoon_hil"])
    assert g.exchange([1.0]) is None and g.drops == 1                       # no plant: bounded wait, counted, no exception
    g.link.close()


def test_shared_memory_mailbox_never_returns_a_torn_frame():
    box = HG.SharedMemoryExchange(capacity=256)
    try:
        assert box.read() is None
        stop, seen = [], []

        def writer():
            k = 0
            while not stop:
                k += 1
                box.write(HG.encode_frame(k, k, [float(k)] * 8))
        th = threading.Thread(target=writer, daemon=True); th.start()
        t0 = time.time()
        while time.time() - t0 < 0.5:
            b = box.read()
            if b:
                d = HG.decode_frame(b)                                       # CRC verifies integrity
                assert d["values"] == pytest.approx([float(d["seq"])] * 8)
                seen.append(d["seq"])
        stop.append(1); th.join(1.0)
        assert len(seen) > 50 and seen == sorted(seen)
        with pytest.raises(HG.FrameError):
            box.write(b"x" * 1000)
    finally:
        box.close(unlink=True)


# ------------------------------------------------------------------ tag mapping
TAGS = """
device: {name: t, byte_order: big, word_order: big}
tags:
  - {tag: A, canonical: p, source: {space: holding, address: 0, type: s16}, scale: 0.1, lo: -1000, hi: 1000}
  - {tag: B, canonical: e, source: {space: holding, address: 1, type: u32}, lo: 0, hi: 4.0e9}
  - {tag: C, canonical: f, source: {space: holding, address: 3, type: f32}}
  - {tag: D, canonical: cb, source: {space: holding, address: 5, type: bit, bit: 2}}
  - {tag: E, canonical: cb_inv, source: {space: holding, address: 5, type: bit, bit: 2}, invert: true}
  - {tag: F, canonical: mode, source: {space: holding, address: 6, type: u16}, enum: {0: 0, 1: 1, 2: 2}}
  - {tag: G, canonical: bcd, source: {space: holding, address: 7, type: bcd16}}
  - {tag: H, canonical: lw, source: {space: holding, address: 8, type: u32, word_order: little}}
  - {tag: I, canonical: le, source: {space: holding, address: 10, type: s16, byte_order: little}}
  - {tag: J, canonical: tap, source: {space: holding, address: 11, type: s16}, lo: -16, hi: 16, writable: true}
"""


def _regs():
    f = struct.unpack(">HH", struct.pack(">f", 49.95))
    return {("holding", 0): 0xFFF6, ("holding", 1): 0x0001, ("holding", 2): 0x0002, ("holding", 3): f[0], ("holding", 4): f[1], ("holding", 5): 0b100, ("holding", 6): 2,
            ("holding", 7): 0x1234, ("holding", 8): 0x0002, ("holding", 9): 0x0001, ("holding", 10): 0x0A00, ("holding", 11): 0xFFFD}


def test_tagmap_decodes_every_type_order_and_bit():
    tm = TM.TagMap.from_text(TAGS)
    assert tm.validate() == []
    s = {x.point: x for x in tm.decode(_regs(), 1.0)}
    assert s["p"].value == pytest.approx(-1.0) and s["e"].value == 65538 and s["f"].value == pytest.approx(49.95, abs=1e-4)
    assert s["cb"].value is True and s["cb_inv"].value is False and s["mode"].value == 2 and s["bcd"].value == 1234
    assert s["lw"].value == 0x00010002 and s["le"].value == 10 and s["tap"].value == -3
    assert all(x.quality is Quality.GOOD for x in s.values())


def test_tagmap_invalid_instead_of_silent_zero():
    tm = TM.TagMap.from_text(TAGS)
    r = _regs(); del r[("holding", 4)]; r[("holding", 0)] = 0x7FFF; r[("holding", 6)] = 9; r[("holding", 7)] = 0x12AB
    s = {x.point: x for x in tm.decode(r, 1.0)}
    assert s["f"].quality is Quality.INVALID and s["p"].quality is Quality.INVALID and s["mode"].quality is Quality.INVALID and s["bcd"].quality is Quality.INVALID
    assert s["e"].quality is Quality.GOOD


def test_tagmap_validation_catches_config_mistakes_and_write_limits():
    bad = """
tags:
  - {tag: A, canonical: x, source: {space: holding, address: 0, type: u32}}
  - {tag: A, canonical: y, source: {space: holding, address: 1, type: u16}}
  - {tag: B, canonical: x, source: {space: holding, address: 9, type: bit}}
  - {tag: C, canonical: z, source: {space: holding, address: 70000, type: u16}, scale: 0}
  - {tag: D, canonical: w, source: {space: holding, address: 2, type: wat}}
  - {tag: E, canonical: v, source: {space: holding, address: 20, type: s16}, writable: true}
"""
    e = " | ".join(TM.TagMap.from_text(bad).validate())
    for frag in ("duplicate tag A", "mapped twice", "bit type needs bit", "outside 0..65535", "scale 0", "unknown type", "overlaps", "writable tag needs finite"):
        assert frag in e, frag
    tm = TM.TagMap.from_text(TAGS)
    assert tm.encode_write("tap", -3) == {("holding", 11): 0xFFFD}
    with pytest.raises(TM.TagMapError):
        tm.encode_write("tap", 99)
    with pytest.raises(TM.TagMapError):
        tm.encode_write("p", 1)                                              # not writable
    with pytest.raises(TM.TagMapError):
        TM.TagMap.from_text("tags: [{tag: A}]")


# ------------------------------------------------------------------ declarative grid codes
def test_shipped_grid_codes_load_and_curves_match_the_standard_equations():
    codes = {f: GC.load(os.path.join(CFG, "gridcodes", f)) for f in os.listdir(os.path.join(CFG, "gridcodes"))}
    assert len(codes) == 5 and all(not c.verified for c in codes.values())            # honest: illustrative until a utility certifies
    iec = codes["IN-IEGC-ILLUSTRATIVE.yaml"]
    assert iec.curves["IEC_NI"].time_s(10, 1.0) == pytest.approx(0.14 / (10 ** 0.02 - 1))       # IEC 60255-151: 2.97 s
    assert iec.curves["IEC_EI"].time_s(10, 1.0) == pytest.approx(80 / (100 - 1))
    ieee = codes["US-NERC-ILLUSTRATIVE.yaml"]
    assert ieee.curves["IEEE_MI"].time_s(10, 1.0) == pytest.approx(0.0515 / (10 ** 0.02 - 1) + 0.114)
    assert math.isinf(iec.curves["IEC_NI"].time_s(1.0, 1.0)) and iec.curves["DT_INST"].time_s(3, 1) == 0.05
    assert codes["US-NERC-ILLUSTRATIVE.yaml"].f_nom_hz == 60.0 and codes["EU-SOGL-ILLUSTRATIVE.yaml"].rocof_limit_hz_s == 2.0


def test_grid_code_parser_rejects_inconsistent_files():
    base = yaml.safe_load(open(os.path.join(CFG, "gridcodes", "IN-IEGC-ILLUSTRATIVE.yaml")))
    def mut(f):
        d = yaml.safe_load(yaml.safe_dump(base)); f(d); return d
    cases = [(lambda d: d.update(bogus=1), "unknown keys"), (lambda d: d.update(schema=2), "schema"), (lambda d: d["frequency"].update(normal_band_hz=[50.1, 50.2]), "bracket"),
             (lambda d: d["frequency"]["ufls"].reverse(), "highest to the lowest"), (lambda d: d["frequency"]["ufls"][0].update(hz=49.95), "UFLS stage outside"),
             (lambda d: d["frequency"]["ufls"][0].update(shed_pct=120), "UFLS"), (lambda d: d["frequency"]["ofgs"][0].update(hz=50.0), "over-frequency"),
             (lambda d: d.update(f_nom_hz=75), "40-70"), (lambda d: d.update(family="XYZ"), "IEC or IEEE")]
    for f, frag in cases:
        with pytest.raises(GC.GridCodeError, match=frag):
            GC.parse(mut(f))


def test_relay_verification_flags_miscoordination_and_slow_clearing():
    gc = GC.load(os.path.join(CFG, "gridcodes", "IN-IEGC-ILLUSTRATIVE.yaml"))
    ok = GC.check_relays(gc, [{"name": "D", "curve": "IEC_NI", "pickup_a": 400, "setting": 0.1}, {"name": "U", "curve": "IEC_NI", "pickup_a": 600, "setting": 0.3, "backup_for": "D"}], {"D": 6000, "U": 6000})
    assert ok["ok"] and any(r.get("margin_s", 0) > 0.3 for r in ok["rows"])
    tight = GC.check_relays(gc, [{"name": "D", "curve": "IEC_NI", "pickup_a": 400, "setting": 0.1}, {"name": "U", "curve": "IEC_NI", "pickup_a": 400, "setting": 0.12, "backup_for": "D"}], {"D": 6000, "U": 6000})
    assert not tight["ok"] and "margin" in tight["findings"][0]
    slow = GC.check_relays(gc, [{"name": "S", "curve": "IEC_LTI", "pickup_a": 400, "setting": 1.0}], {"S": 800})
    assert not slow["ok"] and "exceeds the code limit" in slow["findings"][0]
    assert not GC.check_relays(gc, [{"name": "S", "curve": "NOPE", "pickup_a": 400, "setting": 1.0}], {"S": 800})["ok"]
    assert not GC.check_relays(gc, [{"name": "S", "curve": "IEC_NI", "pickup_a": 900, "setting": 1.0}], {"S": 800})["ok"]          # below pickup
    assert GC.ufls_check(gc, [(49.2, 5), (49.0, 10), (48.8, 10), (48.6, 10)]) == []
    assert len(GC.ufls_check(gc, [(49.2, 5), (49.0, 3)])) == 3


# ------------------------------------------------------------------ coupled economic-physical clearing
def test_coupled_clearing_matches_dc_market_and_prices_congestion_and_ntc():
    from gridos.l1_twin.powerflow import Network
    from gridos.l3_packets import market as MK, market_coupled as MC
    net = Network.from_json("ieee30").with_derived_ratings()
    ids = [int(b) for b in net.bus[:, 0]]
    zones = {"A": ids[:15], "B": ids[15:]}
    r = MC.clear_coupled(net, zones)
    assert r.gen_cost == pytest.approx(MK.clear(net, MK.default_costs(net)).cost, rel=1e-6)      # same optimum as the existing DC market clearing
    assert r.zone_price["B"] > r.zone_price["A"] + 1.0                                           # congestion separates the zones
    assert np.all(np.abs(r.flow) <= MC.DCModel(net).rate + 1e-6) and r.shed.sum() == 0
    capped = MC.clear_coupled(net, zones, ntc={("A", "B"): 5.0})
    assert capped.border_flow_mw[("A", "B")] == pytest.approx(5.0, abs=1e-6) and capped.shed.sum() > 10 and capped.total_cost > r.total_cost
    taxed = MC.clear_coupled(net, zones, tariff={("A", "B"): 50.0})
    assert taxed.tariff_cost == pytest.approx(50.0 * abs(taxed.border_flow_mw[("A", "B")]), rel=1e-4) and taxed.total_cost > r.total_cost


def test_ac_verification_loop_runs_and_reports():
    from gridos.l1_twin.powerflow import Network
    from gridos.l3_packets import market_coupled as MC
    net = Network.from_json("ieee30").with_derived_ratings()
    ids = [int(b) for b in net.bus[:, 0]]
    r = MC.clear_with_ac_check(net, {"A": ids[:15], "B": ids[15:]})
    assert r.ac_converged and 1 <= r.ac_rounds <= 4 and r.ac_overloads == []


# ------------------------------------------------------------------ crypto suites / PKCS#11 / residency
@pytest.mark.parametrize("suite", ["ED25519", "FIPS_140_3", "FIPS_140_3_P384", "EU_ELDAS" if False else "EU_EIDAS"])
def test_every_builtin_suite_signs_verifies_and_rejects_tampering(suite):
    p = CS.SoftwareProvider("IN")
    pub = p.generate("k", suite)
    sig = p.sign("k", b"breaker open")
    assert CS.verify(suite, pub, b"breaker open", sig) and not CS.verify(suite, pub, b"breaker clos", sig)
    assert not CS.verify(suite, pub, b"breaker open", sig[:-1] + bytes([sig[-1] ^ 1]))
    assert not CS.verify(suite, CS.SoftwareProvider().generate("o", suite), b"breaker open", sig)


class _FakePk:
    CKA_CLASS, CKA_TOKEN, CKA_VERIFY, CKA_EC_PARAMS, CKA_LABEL, CKA_PRIVATE, CKA_SENSITIVE, CKA_EXTRACTABLE, CKA_SIGN, CKA_EC_POINT = range(10)
    CKO_PUBLIC_KEY, CKO_PRIVATE_KEY, CKM_EC_KEY_PAIR_GEN, CKM_ECDSA_SHA256, CKM_ECDSA_SHA384 = 100, 101, 102, 103, 104

    class Mechanism:
        def __init__(self, m, p):
            self.m = m


class _FakeSession:
    """PyKCS11-shaped token backed by `cryptography`; records the templates so the test can assert keys are non-extractable."""

    def __init__(self):
        self.keys, self.templates = {}, []

    def generateKeyPair(self, pub_t, prv_t, mecha=None):
        from cryptography.hazmat.primitives.asymmetric import ec
        d = dict(prv_t); self.templates.append(d)
        params = bytes(dict(pub_t)[_FakePk.CKA_EC_PARAMS])
        curve = ec.SECP256R1() if params.hex() == "06082a8648ce3d030107" else ec.SECP384R1()
        self.keys[dict(pub_t)[_FakePk.CKA_LABEL]] = ec.generate_private_key(curve)

    def findObjects(self, tmpl):
        t = dict(tmpl); lab = t[_FakePk.CKA_LABEL]
        return [(lab, t[_FakePk.CKA_CLASS])] if lab in self.keys else []

    def getAttributeValue(self, obj, attrs, allAsBinary=False):
        from cryptography.hazmat.primitives import serialization
        pt = self.keys[obj[0]].public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        return [list(bytes([0x04, len(pt)]) + pt)]

    def sign(self, obj, data, mech):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec, utils
        h = hashes.SHA256() if mech.m == _FakePk.CKM_ECDSA_SHA256 else hashes.SHA384()
        r, s = utils.decode_dss_signature(self.keys[obj[0]].sign(data, ec.ECDSA(h)))
        n = 32 if mech.m == _FakePk.CKM_ECDSA_SHA256 else 48
        return list(r.to_bytes(n, "big") + s.to_bytes(n, "big"))             # PKCS#11 returns raw r||s


def test_pkcs11_provider_keeps_keys_non_extractable_and_signatures_verify():
    sess = _FakeSession()
    prov = CS.Pkcs11Provider(sess, _FakePk, region="IN")
    pub = prov.generate("hv-sign", "FIPS_140_3")
    sig = prov.sign("hv-sign", b"cmd")
    assert len(sig) == 64 and CS.verify("FIPS_140_3", pub, b"cmd", sig) and not CS.verify("FIPS_140_3", pub, b"cmd2", sig)
    t = sess.templates[0]
    assert t[_FakePk.CKA_SENSITIVE] is True and t[_FakePk.CKA_EXTRACTABLE] is False and t[_FakePk.CKA_TOKEN] is True
    pub2 = prov.generate("p384", "FIPS_140_3_P384")
    assert CS.verify("FIPS_140_3_P384", pub2, b"x", prov.sign("p384", b"x"))
    with pytest.raises(CS.CryptoSuiteError):
        prov.public("missing")
    with pytest.raises(CS.CryptoSuiteError):
        prov.generate("e", "ED25519")


def test_custom_sovereign_suite_plugs_in_and_unknown_is_refused():
    store = {}
    CS.register_suite(CS.CryptoSuite("TOY_SOVEREIGN", "toy", standards="test only"), generate=lambda: os.urandom(32), sign=lambda k, d: hashlib.sha3_256(k + d).digest(),
                      public=lambda k: hashlib.sha3_256(b"pub" + k).digest(), verify=lambda pub, d, s: True)
    p = CS.SoftwareProvider("XX")
    p.generate("k", "TOY_SOVEREIGN")
    assert len(p.sign("k", b"d")) == 32 and "TOY_SOVEREIGN" in CS.suites()
    with pytest.raises(CS.CryptoSuiteError):
        CS.register_suite(CS.CryptoSuite("BROKEN", "sm2"))
    with pytest.raises(CS.CryptoSuiteError, match="unknown crypto suite"):
        CS.get_suite("NOPE")


def test_residency_policy_denies_by_default_and_blocks_wrong_region_custody():
    pol = CS.ResidencyPolicy({"IN": {"IN"}, "EU": {"EU", "DE"}}, require_validated_for=frozenset({"EU"}))
    in_hsm, eu_hsm = CS.SoftwareProvider("IN"), CS.SoftwareProvider("EU")
    keys = CS.JurisdictionKeys(in_hsm, pol)
    pub = keys.create("IN", "grid-ops", "FIPS_140_3")
    assert CS.verify("FIPS_140_3", pub, b"m", keys.sign("IN", "grid-ops", b"m"))
    with pytest.raises(CS.ResidencyError, match="may not live"):
        keys.create("EU", "ops", "FIPS_140_3")                              # EU keys may not be created in an Indian HSM
    with pytest.raises(CS.ResidencyError, match="default deny"):
        keys.create("US", "ops")
    with pytest.raises(CS.ResidencyError, match="validated"):
        CS.JurisdictionKeys(eu_hsm, pol).create("EU", "ops", "EU_EIDAS")        # suite not marked module_validated
    assert not CS.get_suite("FIPS_140_3").module_validated                    # never claims validation by itself


# ------------------------------------------------------------------ protection latency budget
def test_islanding_budget_fits_the_grid_code_and_measures_real_decision_time():
    from gridos.l4_ai import protection_budget as PB
    from gridos.l4_ai.cascade_guard import CascadeGuard
    gc = GC.load(os.path.join(CFG, "gridcodes", "IN-IEGC-ILLUSTRATIVE.yaml"))
    g = CascadeGuard({"L1": 0})
    loading = np.array([90.0])
    measured = PB.measure_decision_ms(lambda: g._max(loading))
    b = PB.islanding_budget(gc, max(g.decision_s * 1000.0, measured), "fibre_wan")
    ufls_ms = gc.ufls[0].delay_s * 1000.0
    r = PB.check(b, ufls_ms + 100.0, "UFLS stage 1 chain")
    assert r["ok"] and measured < 5.0 and b.breaker_ms == gc.breaker_operating_ms
    assert not PB.check(PB.islanding_budget(gc, 50.0, "satellite"), 250.0, "satellite")["ok"]       # a GEO link cannot meet a sub-second scheme


# ------------------------------------------------------------------ onboarding CLI
EX = os.path.join(CFG, "onboarding", "example_country")


@pytest.fixture
def example(tmp_path):
    d = tmp_path / "ex"
    shutil.copytree(EX, d)
    return d


def test_onboarding_example_passes_all_four_steps(example, capsys):
    from gridos.onboard.cli import main
    assert main(["--profile", str(example / "country.yaml"), "all", "--json"]) == 0
    import json
    rep = {r["step"]: r for r in json.loads(capsys.readouterr().out)}
    assert rep["map-tags"]["tags"] == 4 and rep["map-tags"]["capture"]["invalid_by_point"] == {}
    assert abs(rep["tune-physics"]["params"]["h_s"] - 4.2) < 0.8 and rep["tune-physics"]["fit"]["rmse_after"] < rep["tune-physics"]["fit"]["rmse_before"]
    assert rep["tune-physics"]["fault_levels"][0]["x_pu"] == pytest.approx(100.0 / 4000.0)
    assert rep["sync-protection"]["ok"] and any("illustrative" in w for w in rep["sync-protection"]["warnings"])
    L = rep["train-local-ai"]
    assert L["load"]["beats_naive"] and L["load"]["mape_pct"] < L["load"]["naive_mape_pct"]
    assert {s["meter"] for s in L["theft"]["top_suspects"][:3]} == {"M005", "M017", "M033"}
    assert os.path.exists(example / "out" / "models_manifest.json") and os.path.exists(example / "out" / "load_model.joblib")


def test_onboarding_fails_loudly_on_bad_inputs(example):
    from gridos.onboard.cli import main
    prof = example / "country.yaml"
    d = yaml.safe_load(prof.read_text())
    tags = yaml.safe_load((example / "tags.yaml").read_text()); tags["tags"][1]["source"]["address"] = 0       # overlaps tag 0
    (example / "tags.yaml").write_text(yaml.safe_dump(tags))
    assert main(["--profile", str(prof), "map-tags"]) == 1
    d["protection"]["relays"][1]["setting"] = 0.105                                                              # backup nearly as fast as primary
    prof.write_text(yaml.safe_dump(d))
    assert main(["--profile", str(prof), "sync-protection"]) == 1
    d["protection"]["relays"][1]["setting"] = 0.3; d["protection"]["ufls_configured"] = [[49.2, 5]]
    prof.write_text(yaml.safe_dump(d))
    assert main(["--profile", str(prof), "sync-protection"]) == 1
    d["pack"] = "NOT_A_PACK"
    prof.write_text(yaml.safe_dump(d))
    assert main(["--profile", str(prof), "sync-protection"]) == 1                                                # step errors are reported, not raised
    assert main(["--profile", str(example / "missing.yaml"), "map-tags"]) == 2
    prof.write_text("country: x\npack: US_NA\nbogus: 1\n")
    assert main(["--profile", str(prof), "map-tags"]) == 2


def test_onboarding_rejects_unusable_training_data(example, tmp_path):
    from gridos.onboard.cli import main
    (example / "load.csv").write_text("ts_h,load_mw,temp_c\n" + "\n".join(f"{i},1000,20" for i in range(48)))
    assert main(["--profile", str(example / "country.yaml"), "train-local-ai"]) == 1
    (example / "freq_event.csv").write_text("t,f\n0,50\n1,50\n")
    assert main(["--profile", str(example / "country.yaml"), "tune-physics"]) == 1


def test_gridos_cli_exposes_onboard_and_license(example, capsys):
    from gridos.sim.cli import main
    assert main(["onboard", "--profile", str(example / "country.yaml"), "map-tags"]) == 0
    assert main(["license", "keygen", "--out-dir", str(example / "keys")]) == 0
    assert (example / "keys" / "public.key").exists()
    assert (example / "keys" / "private.key").exists()
    if os.name == "posix":
        assert oct(os.stat(example / "keys" / "private.key").st_mode)[-3:] == "600"
