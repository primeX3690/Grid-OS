"""Software-side latency budget: where the time goes between a measurement and an actuator command for each interface, measured with
perf_counter_ns on this machine (loopback). Budgets are the IEC 61850-5 transfer-time classes (TT6 3 ms, TT5 10 ms, TT4 20 ms, TT3 100 ms,
TT2 500 ms, TT1 1000 ms) or an operational choice, as named per chain.
What this measures: encode + OS network stack on loopback + decode + control logic, in one process, on a non-real-time kernel.
What it does NOT measure: NIC/driver, switch queuing, serialization on 100 Mbit/1 Gbit links, PTP/clock sync error, a real-time OS, protection-relay
hardware, GC pauses on the target device. A pass here is necessary, not sufficient.
"""
from __future__ import annotations

import socket
import statistics
import time

from gridos.l1_twin import iec61850 as I
from gridos.l1_twin.ieee2030_5 import DerAdapter, DerControl, Sep2Client, Sep2Server
from gridos.l4_ai.gen_protection import LossOfSyncConfig, LossOfSyncRelay

TT = {"TT6_3ms": 3.0, "TT5_10ms": 10.0, "TT4_20ms": 20.0, "TT3_100ms": 100.0, "TT2_500ms": 500.0, "TT1_1000ms": 1000.0}


def _pct(xs: list, p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(p / 100 * len(s)))]


def _summ(samples_ns: list) -> dict:
    ms = [x / 1e6 for x in samples_ns]
    return {"n": len(ms), "p50_ms": round(statistics.median(ms), 4), "p95_ms": round(_pct(ms, 95), 4), "p99_ms": round(_pct(ms, 99), 4), "max_ms": round(max(ms), 4)}


def _raw_pair():
    try:
        rx = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x88B8)); rx.bind(("lo", 0)); rx.settimeout(0.5)
        tx = socket.socket(socket.AF_PACKET, socket.SOCK_RAW); tx.bind(("lo", 0))
        return tx, rx, "AF_PACKET raw Ethernet on lo (real GOOSE framing)"
    except (AttributeError, PermissionError, OSError):
        a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); a.bind(("127.0.0.1", 0)); a.settimeout(0.5)
        b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        b.connect(a.getsockname())
        class _Tx:
            def send(self, data): b.send(data)
        return _Tx(), a, "UDP on 127.0.0.1 (raw Ethernet not permitted here)"


def goose_trip_chain(n: int = 1000) -> dict:
    tx, rx, transport = _raw_pair()
    relay = LossOfSyncRelay(LossOfSyncConfig())
    pub = I.GoosePublisher("IED/LLN0$GO$trip", "IED/LLN0$DS", "TRIP", appid=0x1000)
    sub = I.GooseSubscriber("IED/LLN0$GO$trip", appid=0x1000)
    stages = {k: [] for k in ("decide", "encode", "transport", "decode", "apply", "total")}
    breaker = {"closed": True}
    now = time.time()
    for i in range(n + 20):
        t0 = time.perf_counter_ns()
        trip = relay.step(now + i * 0.001, complex(0.5 + 0.0001 * i, 0.1))
        t1 = time.perf_counter_ns()
        frame = pub.publish([bool(i & 1), float(i)], now + i)[0]
        t2 = time.perf_counter_ns()
        tx.send(frame)
        while True:
            got = rx.recv(2000)
            if got[:6] == frame[:6] and got[12:14] in (b"\x88\xb8", b"\x81\x00"):
                break
            if len(got) < 14:
                continue
        t3 = time.perf_counter_ns()
        sub.receive(got, now + i)
        t4 = time.perf_counter_ns()
        breaker["closed"] = not sub.values[0]
        t5 = time.perf_counter_ns()
        if i >= 20:
            for k, (a, b) in zip(("decide", "encode", "transport", "decode", "apply"), ((t0, t1), (t1, t2), (t2, t3), (t3, t4), (t4, t5))):
                stages[k].append(b - a)
            stages["total"].append(t5 - t0)
    tx_close = getattr(tx, "close", None)
    if tx_close:
        tx_close()
    rx.close()
    out = {k: _summ(v) for k, v in stages.items()}
    out["transport_used"] = transport
    out["budget_ms"] = TT["TT6_3ms"]; out["budget_name"] = "IEC 61850-5 TT6 (protection trip, 3 ms)"
    out["meets_budget_p99"] = out["total"]["p99_ms"] <= out["budget_ms"]
    return out


def mms_read_chain(n: int = 300, port: int = 10132) -> dict | None:
    if not I.have_libiec61850():
        return None
    srv = I.MmsServer(port=port); srv.start()
    try:
        srv.update("TotW", 100.0)
        c = I.MmsClient(port=port); c.connect()
        ts = []
        for i in range(n + 10):
            t0 = time.perf_counter_ns(); c.read_float(srv.ref("TotW")); t1 = time.perf_counter_ns()
            if i >= 10:
                ts.append(t1 - t0)
        c.close()
    finally:
        srv.stop()
    out = {"read": _summ(ts), "budget_ms": TT["TT3_100ms"], "budget_name": "IEC 61850-5 TT3 (operational read, 100 ms)"}
    out["meets_budget_p99"] = out["read"]["p99_ms"] <= out["budget_ms"]
    return out


def sep2_control_chain(n: int = 100) -> dict:
    clk = [1000]
    srv = Sep2Server(clock=lambda: clk[0]).start()
    try:
        srv.add_control(DerControl("C", 900, 10_000, fixed_w_pct100=-4000))
        cli, ad = Sep2Client(srv.base), DerAdapter(40.0)
        ts = []
        for i in range(n + 5):
            t0 = time.perf_counter_ns(); ad.setpoint_mw(cli.active_control()); t1 = time.perf_counter_ns()
            if i >= 5:
                ts.append(t1 - t0)
    finally:
        srv.stop()
    out = {"poll_and_map": _summ(ts), "budget_ms": TT["TT1_1000ms"], "budget_name": "operational (2030.5 poll, 1 s)"}
    out["meets_budget_p99"] = out["poll_and_map"]["p99_ms"] <= out["budget_ms"]
    return out


def dlms_poll_chain(n: int = 300) -> dict:
    from gridos.l1_twin import dlms as D
    srv = D.MeterServer()
    cli = D.MeterClient(lambda b: srv.handle(b, 0.0))
    t0 = time.perf_counter_ns(); assert cli.associate() == "OK"; assoc = time.perf_counter_ns() - t0
    ts = []
    for _ in range(n):
        t0 = time.perf_counter_ns(); cli.get(3, bytes([1, 0, 1, 8, 0, 255])); ts.append(time.perf_counter_ns() - t0)
    out = {"hls5_association_ms": round(assoc / 1e6, 3), "get": _summ(ts), "budget_ms": TT["TT1_1000ms"], "budget_name": "metering read (1 s), transport excluded"}
    out["meets_budget_p99"] = out["get"]["p99_ms"] <= out["budget_ms"]
    return out


def run_all(n: int = 500) -> dict:
    return {"goose_trip": goose_trip_chain(n), "mms_read": mms_read_chain(max(100, n // 3)), "sep2_control": sep2_control_chain(max(50, n // 10)),
            "dlms_poll": dlms_poll_chain(max(100, n // 3)),
            "caveat": "software-only, loopback, one process, non-real-time kernel; excludes NIC, switch, wire serialisation, PTP error and target hardware"}
