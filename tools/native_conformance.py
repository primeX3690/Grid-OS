#!/usr/bin/env python3
"""Generate golden conformance vectors from the Python reference implementation.

The Rust crates (native/gridos-edge, native/gridos-mesh) and the Go gateway (native/meter-gateway) are *ports* of Python modules; the
Python code stays the executable specification. This script runs the Python modules on seeded random inputs and writes what they
return to native/conformance/*.json; the native test-suites replay the same inputs and must produce the same outputs.

    python tools/native_conformance.py            # (re)generate native/conformance/*.json
    python tools/native_conformance.py --check    # exit 1 if the committed vectors differ from a fresh run (CI)

Vectors are deterministic (fixed seeds; Ed25519 signatures are deterministic), so --check is a byte comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from gridos.l1_twin import dlms, hil_driver
from gridos.l1_twin.goao_rx import GoaoReceiver
from gridos.l1_twin.powerflow import Network, PowerFlowError, ac_power_flow
from gridos.l1_twin.smart_meter import MeterConfig, SmartMeter
from gridos.l1_twin.distance_relay import RelaySettings, in_zone, trip_time
from gridos.l2_mesh import batch as batchmod
from gridos.l2_mesh.crypto import Identity, canonical, sha3, verify
from gridos.l2_mesh.dag import Tx
from gridos.l2_mesh.replay import ReplayWindow
from gridos.l4_ai import black_start_fsm as bsf
from gridos.l4_ai.anomaly_trigger import AnomalyTrigger, TriggerConfig, line_vcpi

OUT = Path(__file__).resolve().parent.parent / "native" / "conformance"


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o)}")


def dump(name: str, obj) -> bytes:
    return (json.dumps(obj, indent=None, separators=(",", ":"), sort_keys=True, default=_np) + "\n").encode()


def approx_equal(a, b, rel: float = 1e-9, abs_tol: float = 1e-12) -> bool:
    """Structural equality where floats may differ by libm/BLAS last-bit noise (sin/cos/atan2 and BLAS kernels depend on the CPU the code runs on);
    ints, bools, strings, keys and list lengths must match exactly, so any real change in behaviour still fails."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(approx_equal(a[k], b[k], rel, abs_tol) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(approx_equal(x, y, rel, abs_tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)
    return a == b


def fnum(x: float):
    """JSON cannot carry inf/nan: encode as strings the native readers understand."""
    if isinstance(x, float) and math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return x


def key_from_seed(seed: bytes) -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(seed)


def pub_of(sk: Ed25519PrivateKey) -> bytes:
    return sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


# ------------------------------------------------------------------------------------------------------ GOAO receiver
def gen_goao() -> dict:
    rng = random.Random(8101)
    cases = []
    for ci in range(60):
        bits = rng.choice([16, 16, 12])
        policy = rng.choice(["hold", "zero"])
        wd = rng.choice([0.0, 0.05, 0.5])
        v_range = rng.choice([10.0, 10.0, 5.0])
        rx = GoaoReceiver(bits=bits, v_range=v_range, policy=policy, watchdog_s=wd)
        seq = rng.choice([1, 100, 0xFFFFFFF0, 0x7FFFFFF0])
        t = 0.0
        steps = []
        lim = (1 << (bits - 1)) - 1
        for _ in range(80):
            t += rng.choice([0.001, 0.01, 0.04, 0.2, 0.7])
            kind = rng.choices(["ok", "gap", "dup", "old", "crc", "len", "hdr", "bits", "tick", "tickonly"], [30, 6, 5, 5, 4, 3, 3, 3, 4, 4])[0]
            if kind == "tick" or kind == "tickonly":
                steps.append({"op": "tick", "t": t})
                steps[-1]["exp"] = {"ret": rx.tick(t)}
            else:
                codes = [rng.randint(-lim - 1 if rng.random() < 0.05 else -lim, lim) for _ in range(16)]
                fbits = bits
                if kind == "ok":
                    seq = (seq + 1) & 0xFFFFFFFF; s = seq
                elif kind == "gap":
                    seq = (seq + rng.randint(2, 9)) & 0xFFFFFFFF; s = seq
                elif kind == "dup":
                    s = seq
                elif kind == "old":
                    s = (seq - rng.randint(1, 5)) & 0xFFFFFFFF
                else:
                    s = (seq + 1) & 0xFFFFFFFF
                if kind == "bits":
                    fbits = 12 if bits == 16 else 16
                data = hil_driver.pack_frame(s, fbits, codes)
                if kind == "crc":
                    ba = bytearray(data); ba[rng.randrange(0, len(ba) - 4)] ^= 0x40; data = bytes(ba)
                elif kind == "len":
                    data = data[:-rng.randint(1, 6)] if rng.random() < 0.5 else data + b"\x00" * rng.randint(1, 4)
                elif kind == "hdr":
                    body = bytearray(data[:-4]); body[0] = ord("X") if rng.random() < 0.5 else body[0]; body[4] = 9 if body[0] == data[0] else body[4]
                    data = bytes(body) + struct.pack("!I", zlib.crc32(bytes(body)) & 0xFFFFFFFF)
                ret = rx.feed(data, t)
                if kind == "ok" and ret == 0:
                    pass
                steps.append({"op": "feed", "t": t, "hex": data.hex(), "exp": {"ret": ret}})
                if ret == 0 and kind not in ("ok", "gap"):
                    pass
                if kind in ("ok", "gap") and ret == 0:
                    pass
            steps[-1]["exp"].update({"volts": rx.volts, "codes": list(rx.codes), "state": rx.state, "counters": list(rx.counters())})
        cases.append({"bits": bits, "policy": policy, "watchdog_s": wd, "v_range": v_range, "steps": steps})
    return {"cases": cases}


# ------------------------------------------------------------------------------------------------------ anomaly trigger
def gen_trigger() -> dict:
    rng = random.Random(8102)
    freq_cases = []
    for ci in range(40):
        cfg = TriggerConfig(rocof_window_s=rng.choice([0.1, 0.1, 0.2]), rocof_df_hz=rng.choice([0.2, 0.2, 0.1]), f_nom=rng.choice([50.0, 60.0]),
                            band_hz=rng.choice([0.5, 0.5, 0.3]), band_delay_s=rng.choice([0.2, 0.2, 0.05]), min_quality=rng.choice([0.5, 0.5, 0.0]))
        trg = AnomalyTrigger(cfg)
        wheres = ["area", "tie-1", "bus7"][: rng.randint(1, 3)]
        f = {w: cfg.f_nom for w in wheres}
        t, samples, events = 0.0, [], []
        for _ in range(250):
            t += rng.choice([0.01, 0.01, 0.02, 0.005])
            w = rng.choice(wheres)
            r = rng.random()
            if r < 0.02:
                f[w] += rng.choice([-0.4, 0.4, -0.15, 0.25])           # step
            elif r < 0.06:
                f[w] += rng.uniform(-0.05, 0.05)
            f[w] += (cfg.f_nom - f[w]) * 0.003
            fv = f[w] + rng.uniform(-0.002, 0.002)
            q = 1.0 if rng.random() > 0.08 else rng.choice([0.0, 0.3, 0.49])
            if rng.random() < 0.01:
                fv = float("nan")
            samples.append({"t": t, "f": fnum(fv), "where": w, "q": q})
            for e in trg.update_frequency(t, fv, w, q):
                events.append({"t": e.t, "kind": e.kind, "level": e.level, "where": e.where, "value": e.value, "action": e.action})
        freq_cases.append({"cfg": {"rocof_window_s": cfg.rocof_window_s, "rocof_df_hz": cfg.rocof_df_hz, "f_nom": cfg.f_nom, "band_hz": cfg.band_hz,
                                   "band_delay_s": cfg.band_delay_s, "min_quality": cfg.min_quality}, "samples": samples, "events": events})
    vc = []
    trg = AnomalyTrigger()
    for _ in range(30):
        vals = {f"line{k}": rng.uniform(0.0, 1.2) for k in range(rng.randint(1, 8))}
        t = rng.uniform(0, 100)
        ev = [{"t": e.t, "kind": e.kind, "level": e.level, "where": e.where, "value": e.value, "action": e.action} for e in trg.update_vcpi_values(t, vals)]
        vc.append({"t": t, "values": vals, "events": ev})
    ph = []
    for _ in range(30):
        devs = {f"n{k}": rng.uniform(-60, 60) for k in range(rng.randint(1, 6))}
        t = rng.uniform(0, 100)
        ev = [{"t": e.t, "kind": e.kind, "level": e.level, "where": e.where, "value": e.value, "action": e.action} for e in trg.update_phase(t, devs)]
        ph.append({"t": t, "dev": devs, "events": ev})
    # VCPI kernel from real power-flow solutions on a two-bus system, constant-power load swept toward the nose
    kern = []
    for pf_ in (0.95, 0.8, 1.0, 0.9):
        for r_, x_ in ((0.02, 0.1), (0.05, 0.2), (0.0, 0.15)):
            for p in np.arange(10, 700, 17.0):
                q = p * np.tan(np.arccos(pf_))
                bus = np.array([[0, 3, 0, 0, 0, 0, 1, 1.0, 0, 110, 1, 1.1, 0.9], [1, 1, p, q, 0, 0, 1, 1.0, 0, 110, 1, 1.1, 0.0]], float)
                gen = np.array([[0, 0, 0, 1e3, -1e3, 1.0, 1, 1, 1e3, -1e3]], float)
                br = np.array([[0, 1, r_, x_, 0, 0, 0, 0, 1.0, 0, 1, -360, 360]], float)
                net = Network("2bus", 100.0, bus, gen, br)
                try:
                    res = ac_power_flow(net)
                except PowerFlowError:
                    break
                v = float(line_vcpi(net, res)[0])
                # same inputs the Python function extracts (sending end = the end that sends real power)
                if res.p_from[0] >= 0:
                    vs, pr, qr = abs(res.v[0]), -res.p_to[0], -res.q_to[0]
                else:
                    vs, pr, qr = abs(res.v[1]), -res.p_from[0], -res.q_from[0]
                kern.append({"vs": float(vs), "pr": float(pr / 100.0), "qr": float(qr / 100.0), "r": r_, "x": x_, "vcpi": fnum(v)})
    return {"freq": freq_cases, "vcpi_values": vc, "phase": ph, "vcpi_kernel": kern}


# ------------------------------------------------------------------------------------------------------ distance relay
def gen_relay() -> dict:
    rng = random.Random(8103)
    cases = []
    for _ in range(600):
        s = RelaySettings(z1_pct=rng.choice([80.0, 85.0, 70.0]), z2_pct=rng.choice([120.0, 150.0]), t1_s=rng.choice([0.02, 0.0]), t2_s=rng.choice([0.3, 0.4]),
                          characteristic=rng.choice(["mho", "quad"]), quad_r_reach_x=rng.choice([2.0, 1.5]), pott=rng.random() < 0.3)
        zl = complex(rng.uniform(0.001, 0.06), rng.uniform(0.01, 0.3))
        m = rng.uniform(-0.1, 1.8)
        rf = rng.choice([0.0, rng.uniform(0, 1.5) * abs(zl)])
        ang = rng.uniform(-0.6, 0.6)
        za = complex(abs(zl) * m * math.cos(math.atan2(zl.imag, zl.real) + ang) + rf * rng.random(), abs(zl) * m * math.sin(math.atan2(zl.imag, zl.real) + ang))
        zb = za * rng.uniform(0.3, 2.0)
        ta, tb = trip_time(za, zl, s), trip_time(zb, zl, s)
        if s.pott:
            if ta == s.t2_s and tb == s.t1_s:
                ta = min(ta, s.t_pott_s)
            if tb == s.t2_s and ta == s.t1_s:
                tb = min(tb, s.t_pott_s)
        cases.append({"s": {"z1_pct": s.z1_pct, "z2_pct": s.z2_pct, "t1_s": s.t1_s, "t2_s": s.t2_s, "characteristic": s.characteristic, "quad_r_reach_x": s.quad_r_reach_x,
                            "pott": s.pott, "t_pott_s": s.t_pott_s},
                      "zl": [zl.real, zl.imag], "za": [za.real, za.imag], "zb": [zb.real, zb.imag],
                      "in1_a": in_zone(za, zl, s.z1_pct, s), "in2_a": in_zone(za, zl, s.z2_pct, s),
                      "t_f": fnum(ta), "t_t": fnum(tb), "clear_s": fnum(max(ta, tb))})
    return {"cases": cases}


# ------------------------------------------------------------------------------------------------------ black-start model
def _rand_params(rng: random.Random) -> bsf.Params:
    ns, nr, nl = rng.randint(0, 4), rng.randint(0, 3), rng.randint(0, 5)
    gfm = rng.choice([0.0, 40.0, 40.0, 25.0])
    kw = dict(sync_mw=tuple(round(rng.uniform(10, 80), 1) for _ in range(ns)), ren_mw=tuple(round(rng.uniform(5, 50), 1) for _ in range(nr)),
              load_mw=tuple(round(rng.uniform(5, 60), 1) for _ in range(nl)), gfm_pmax=gfm, base_sync_mw=rng.choice([0.0, 60.0, 30.0]))
    if rng.random() < 0.5:                                           # mutated guards / policies: seeded bugs must produce violations in both
        kw.update(cover=rng.choice([0.92, 0.97, 0.88]), ren_frac=rng.choice([0.5, 0.6, 0.4]), handover_sync_ratio=rng.choice([1.2, 1.0, 1.3]),
                  handover_load_ratio=rng.choice([0.85, 0.95]), freeze_pickup_in_handover=rng.random() < 0.7, handover_first=rng.random() < 0.7)
    return bsf.Params(**kw)


def gen_blackstart() -> dict:
    rng = random.Random(8104)
    cases = []
    for _ in range(120):
        p = _rand_params(rng)
        r = bsf.model_check(p)
        cases.append({"p": {"sync_mw": list(p.sync_mw), "ren_mw": list(p.ren_mw), "load_mw": list(p.load_mw), "gfm_pmax": p.gfm_pmax, "base_sync_mw": p.base_sync_mw,
                            "cover": p.cover, "ren_frac": p.ren_frac, "handover_sync_ratio": p.handover_sync_ratio, "handover_load_ratio": p.handover_load_ratio,
                            "spec_cover": p.spec_cover, "spec_ren_frac": p.spec_ren_frac, "spec_handover_ratio": p.spec_handover_ratio,
                            "freeze_pickup_in_handover": p.freeze_pickup_in_handover, "handover_first": p.handover_first},
                      "states": r.states, "transitions": r.transitions, "violations": sorted([v, "/".join(path)] for v, path in r.violations),
                      "stalled": sorted("/".join(x) for x in r.stalled), "n_stuck": len(r.stuck), "complete_reachable": r.complete_reachable,
                      "shortest": r.shortest_to_complete, "adequate": bsf.is_adequate(p), "adequate_hf": bsf.is_adequate_handover_first(p)})
    traces = []
    phases = list(bsf.LEGAL_AFTER)
    details = {"HANDOVER": ["leaving grid-forming", "grid-following", "other"], "PICKUP": ["hospital 12MW", "water 5MW", "town 30MW", "hospital 12MW"]}
    for _ in range(300):
        ev, prev, t = [], "START", 0.0
        for _ in range(rng.randint(1, 12)):
            nxt = sorted(bsf.LEGAL_AFTER[prev])
            ph = rng.choice(nxt) if (nxt and rng.random() < 0.85) else rng.choice(phases + ["BOGUS"])
            t += rng.choice([1.0, 0.5, -0.3, 0.0]) if rng.random() < 0.15 else rng.choice([1.0, 0.5, 2.0])
            ev.append([t, ph, rng.choice(details.get(ph, ["x"]))])
            prev = ph if ph in bsf.LEGAL_AFTER else prev
        loads = None
        if rng.random() < 0.5:
            loads = [["hospital", 1, 12.0], ["water", 2, 5.0], ["town", 3, 30.0]]
        traces.append({"events": ev, "loads": loads, "bad": bsf.check_trace([tuple(e) for e in ev], [tuple(x) for x in loads] if loads else None)})
    return {"cases": cases, "traces": traces}


# ------------------------------------------------------------------------------------------------------ mesh: replay, batch, tx
def gen_replay() -> dict:
    rng = random.Random(8105)
    cases = []
    for size in (1, 2, 8, 63, 64, 65, 128, 1000, 1024):
        for _ in range(4):
            w = ReplayWindow(size)
            hi = rng.choice([0, 5, 2000])
            ops = []
            for _ in range(300):
                kind = rng.random()
                if kind < 0.5:
                    s = hi + rng.randint(1, 3)
                elif kind < 0.8:
                    s = max(0, hi - rng.randint(0, size + 3))
                elif kind < 0.9:
                    s = hi + rng.randint(1, size * 2 + 5)                        # large jump
                else:
                    s = rng.choice([0, -1, hi])
                res = w.check(s)
                ops.append({"seq": s, "check": res})
                if res == "ok":
                    w.accept(s); hi = max(hi, s)
            cases.append({"size": size, "ops": ops})
    return {"cases": cases}


def gen_batch() -> dict:
    rng = random.Random(8106)
    seed = hashlib.sha256(b"gridos-conformance-batch").digest()
    sk = key_from_seed(seed)
    ident = Identity("issuer-A", sk)
    cases = []
    for n in (1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 33, 100):
        bodies = [bytes(rng.getrandbits(8) for _ in range(rng.randint(10, 90))) for _ in range(n)]
        fields = batchmod.seal_batch(ident, bodies)
        cases.append({"seed": seed.hex(), "public": ident.public.hex(), "bodies": [b.hex() for b in bodies], "sigfields": [f.hex() for f in fields]})
    tamper = []
    base = cases[6]
    for kind in ("body", "path", "root", "rootsig", "n", "truncate", "wrongkey"):
        i = rng.randrange(len(base["bodies"]))
        body, sf = bytes.fromhex(base["bodies"][i]), bytearray(bytes.fromhex(base["sigfields"][i]))
        pub = bytes.fromhex(base["public"])
        if kind == "body":
            body = bytes([body[0] ^ 1]) + body[1:]
        elif kind == "path" and len(sf) > 108:
            sf[108] ^= 0x10
        elif kind == "root":
            sf[12] ^= 0x01
        elif kind == "rootsig":
            sf[50] ^= 0x01
        elif kind == "n":
            sf[9] ^= 0x01
        elif kind == "truncate":
            sf = sf[:-5]
        elif kind == "wrongkey":
            pub = pub_of(key_from_seed(hashlib.sha256(b"other").digest()))
        ok, performed = batchmod.verify_batch_sig(pub, bytes(sf), body, set())
        tamper.append({"kind": kind, "public": pub.hex(), "body": body.hex(), "sigfield": bytes(sf).hex(), "valid": ok, "performed": performed})
    return {"cases": cases, "tamper": tamper}


def gen_tx() -> dict:
    rng = random.Random(8107)
    cases = []
    for i in range(40):
        seed = hashlib.sha256(f"tx-key-{i % 5}".encode()).digest()
        sk = key_from_seed(seed)
        ident = Identity(f"node-{i % 5}", sk)
        parents = tuple(sha3(bytes([rng.getrandbits(8) for _ in range(8)])) for _ in range(rng.randint(0, 3)))
        payload = {"mw": rng.randint(1, 900), "dst": f"z{rng.randint(1, 9)}", "ok": rng.random() < 0.5, "note": rng.choice(["a", "b\"c", "ü", ""])}
        tx = Tx.create(ident, parents, rng.choice(["telemetry", "packet", "carbon"]), payload, float(rng.randint(1000, 9000)), seq=rng.randint(0, 50))
        body = Tx.body(tx.issuer, tx.parents, tx.kind, tx.payload, tx.ts, tx.seq)
        mutate = rng.choice(["none", "none", "body", "sig", "id", "pub"])
        pub, sig, tid, b = ident.public, tx.sig, tx.tx_id, body
        if mutate == "body":
            b = body[:-2] + b"X" + body[-1:]
        elif mutate == "sig":
            sig = bytes([sig[0] ^ 1]) + sig[1:]
        elif mutate == "id":
            tid = "0" + tid[1:]
        elif mutate == "pub":
            pub = pub_of(key_from_seed(hashlib.sha256(b"intruder").digest()))
        id_ok = sha3(b + pub) == tid
        sig_ok = verify(pub, sig, b)
        cases.append({"body": b.hex(), "public": pub.hex(), "sig": sig.hex(), "tx_id": tid, "id_ok": id_ok, "sig_ok": sig_ok, "mutate": mutate})
    return {"cases": cases}


# ------------------------------------------------------------------------------------------------------ meter gateway (Go)
def gen_meter() -> dict:
    rng = random.Random(8108)
    ek, ak = hashlib.sha256(b"ek").digest()[:16], hashlib.sha256(b"ak").digest()[:16]
    meters = {}
    for mid in range(1, 9):
        title = struct.pack("!Q", 0x4D45540000000000 + mid)
        meters[mid] = {"title": title.hex(), "ek": ek.hex(), "ak": ak.hex()}
    # TLV parse vectors (from dlms.tlv / dlms.parse)
    tlv_cases = []
    for _ in range(80):
        tag = rng.choice([dlms.AARQ, dlms.AARE, dlms.GET_REQ, dlms.GET_RESP, dlms.EXC_RESP, dlms.RLRQ])
        fields = b"".join(dlms.tlv(rng.choice([dlms.T_CTX, dlms.T_MECH, dlms.T_SAP, dlms.T_TITLE]), bytes(rng.getrandbits(8) for _ in range(rng.choice([0, 3, 20, 130, 200])))) for _ in range(rng.randint(0, 4)))
        raw = dlms.tlv(tag, fields)
        mode = rng.choice(["ok", "ok", "trunc", "trail", "badlen"])
        if mode == "trunc" and len(raw) > 3:
            raw = raw[:-rng.randint(1, 3)]
        elif mode == "trail":
            raw = raw + b"\x00"
        elif mode == "badlen":
            raw = raw[:1] + b"\x81" + raw[2:]
        try:
            p = dlms.parse(raw)
            exp = {"ok": True, "tag": p["tag"], "fields": {str(k): v.hex() for k, v in p["f"].items()}, "raw": p["raw"].hex()}
        except dlms.DlmsError:
            exp = {"ok": False}
        tlv_cases.append({"hex": raw.hex(), "exp": exp})
    # GMAC vectors
    gmac = []
    for _ in range(40):
        mid = rng.randint(1, 8)
        ic = rng.randint(0, 2 ** 32 - 1)
        ch = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 70)))
        title = bytes.fromhex(meters[mid]["title"])
        gmac.append({"title": title.hex(), "ek": ek.hex(), "ak": ak.hex(), "ic": ic, "sc": 0x10, "challenge": ch.hex(), "tag": dlms.gmac_tag(ek, title, ic, 0x10, ak, ch).hex()})
    # telemetry frames (MTR1): see docs/NATIVE.md
    def frame(mid, ic, t, cover, b, ip, inn, p, tamper=None):
        body = b"MTR1" + struct.pack("!BQIdBdddd", 1, mid, ic, t, 1 if cover else 0, b, ip, inn, p)
        tag = dlms.gmac_tag(ek, bytes.fromhex(meters[mid]["title"]), ic, 0x10, ak, body)
        data = bytearray(body + tag)
        if tamper == "body":
            data[20] ^= 1
        elif tamper == "tag":
            data[-1] ^= 1
        elif tamper == "short":
            data = data[:-3]
        return bytes(data)

    class RefGateway:
        """Reference semantics of the Go gateway: length -> magic/version -> meter lookup -> GMAC (constant time) -> replay window on the invocation counter ->
        tamper detectors. A frame that fails authentication never consumes an invocation counter."""
        FRAME_LEN = 4 + 54 + 12

        def __init__(self):
            self.win, self.sm = {}, {}

        def ingest(self, data: bytes):
            if len(data) != self.FRAME_LEN:
                return "short", []
            if data[:4] != b"MTR1" or data[4] != 1:
                return "bad_header", []
            ver, mid, ic, t, flags, b, ip, inn, p = struct.unpack("!BQIdBdddd", data[4:58])
            if mid not in meters:
                return "unknown_meter", []
            m = meters[mid]
            exp = dlms.gmac_tag(ek, bytes.fromhex(m["title"]), ic, 0x10, ak, data[:58])
            import hmac as _h
            if not _h.compare_digest(exp, data[58:]):
                return "bad_tag", []
            w = self.win.setdefault(mid, ReplayWindow(1024))
            r = w.check(ic)
            if r != "ok":
                return r, []
            w.accept(ic)
            meter = self.sm.setdefault(mid, SmartMeter(str(mid), MeterConfig()))
            n0 = len(meter.events)
            meter.sample(t, bool(flags & 1), b, ip, inn, p)
            return "accepted", [{"t": e.t, "kind": e.kind} for e in meter.events[n0:]]

    seqs = []
    for _ in range(20):
        mid = rng.randint(1, 8)
        ref = RefGateway()
        ic, t, steps = 0, 0.0, []
        cover, mag, ip, inn, p = True, 5.0, 10.0, 10.0, 2000.0
        for _ in range(120):
            t += rng.choice([1.0, 15.0, 60.0])
            r = rng.random()
            if r < 0.05: cover = not cover
            if r > 0.95: mag = rng.choice([5.0, 150.0, 20.0])
            if 0.5 < r < 0.58: inn = ip * rng.choice([1.0, 0.7, 0.95])
            if 0.58 < r < 0.62: ip = rng.choice([0.5, 10.0, 25.0])
            if 0.62 < r < 0.66: p = rng.choice([2000.0, -50.0, -5.0])
            kind = rng.choices(["ok", "replay", "tamper", "short", "unknown", "stale", "ic0", "hdr"], [66, 8, 5, 3, 3, 3, 2, 2])[0]
            if kind == "ok":
                ic += rng.choice([1] * 20 + [3] * 3 + [1500])
                data = frame(mid, ic, t, cover, mag, ip, inn, p)
            elif kind == "replay":
                data = frame(mid, max(ic, 1), t, cover, mag, ip, inn, p)
            elif kind == "stale":
                data = frame(mid, max(ic - 5000, 1), t, cover, mag, ip, inn, p)
            elif kind == "ic0":
                data = frame(mid, 0, t, cover, mag, ip, inn, p)
            elif kind == "tamper":
                data = frame(mid, ic + 1, t, cover, mag, ip, inn, p, rng.choice(["body", "tag"]))
            elif kind == "short":
                data = frame(mid, ic + 1, t, cover, mag, ip, inn, p, "short")
            elif kind == "hdr":
                ba = bytearray(frame(mid, ic + 1, t, cover, mag, ip, inn, p)); ba[0] = ord("X"); data = bytes(ba)
            else:
                data = b"MTR1" + struct.pack("!BQIdBdddd", 1, 99, ic + 1, t, 1, mag, ip, inn, p) + b"\x00" * 12
            verdict, evs = ref.ingest(data)
            steps.append({"hex": data.hex(), "kind": kind, "t": t, "verdict": verdict, "events": evs})
        seqs.append({"meter": mid, "steps": steps})
    return {"meters": {str(k): v for k, v in meters.items()}, "tlv": tlv_cases, "gmac": gmac, "frames": seqs,
            "tamper_cfg": {"magnet_mT": 100.0, "bypass_ratio": 0.15, "bypass_min_a": 1.0, "reverse_w": 20.0, "power_cycle_window_s": 600.0, "power_cycle_count": 3}}


def gen_meter_tamper() -> dict:
    """SmartMeter.sample/power_down reference run for the Go detector (independent of framing)."""
    rng = random.Random(8109)
    cases = []
    for _ in range(40):
        cfg = MeterConfig(magnet_mT=rng.choice([100.0, 50.0]), bypass_ratio=rng.choice([0.15, 0.3]), bypass_min_a=rng.choice([1.0, 2.0]), reverse_w=rng.choice([20.0, 5.0]),
                          power_cycle_window_s=rng.choice([600.0, 100.0]), power_cycle_count=rng.choice([3, 2]))
        sm = SmartMeter("m", cfg)
        t, steps = 0.0, []
        for _ in range(150):
            t += rng.choice([1.0, 10.0, 30.0])
            if rng.random() < 0.08:
                sm.power_down(t); steps.append({"op": "down", "t": t}); continue
            ip = rng.choice([0.5, 5.0, 12.0, 30.0]); inn = ip * rng.choice([1.0, 1.0, 0.9, 0.6, 0.0])
            s = {"op": "sample", "t": t, "cover_closed": rng.random() > 0.1, "b_mT": rng.choice([5.0, 5.0, 60.0, 150.0]), "i_phase_a": ip, "i_neutral_a": inn, "p_w": rng.choice([2000.0, 500.0, -10.0, -100.0])}
            sm.sample(t, s["cover_closed"], s["b_mT"], s["i_phase_a"], s["i_neutral_a"], s["p_w"]); steps.append(s)
        cases.append({"cfg": {"magnet_mT": cfg.magnet_mT, "bypass_ratio": cfg.bypass_ratio, "bypass_min_a": cfg.bypass_min_a, "reverse_w": cfg.reverse_w,
                              "power_cycle_window_s": cfg.power_cycle_window_s, "power_cycle_count": cfg.power_cycle_count},
                      "steps": steps, "events": [{"t": e.t, "kind": e.kind} for e in sm.events]})
    return {"cases": cases}


GENERATORS = {"goao": gen_goao, "trigger": gen_trigger, "relay": gen_relay, "blackstart": gen_blackstart, "replay": gen_replay, "batch": gen_batch, "tx": gen_tx,
              "meter": gen_meter, "meter_tamper": gen_meter_tamper}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for name, fn in GENERATORS.items():
        data = dump(name, fn())
        path = OUT / f"{name}.json"
        if a.check:
            if not path.exists():
                bad.append(name)
            elif path.read_bytes() != data and not approx_equal(json.loads(path.read_bytes()), json.loads(data)):
                bad.append(name)
        else:
            path.write_bytes(data)
            print(f"wrote {path.relative_to(OUT.parent.parent)}  {len(data) / 1024:.0f} KiB")
    if bad:
        print("conformance vectors out of date:", ", ".join(bad), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
