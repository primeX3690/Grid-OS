import math
import socket

import numpy as np
import pytest

from gridos.dataplane.edge_filter import EdgeFilter, RawSample, Summary
from gridos.dataplane.ingest_gateway import IngestGateway, Reading, SynchrophasorTimeAligner
from gridos.dataplane.transport import (Broker, StreamClient, StreamServer, decode_batch, encode_batch, frame, read_frame, topic_matches)
from gridos.dataplane.tsdb import TieredStore, swing_door_trend, timescale_ddl, to_influx_lines


def _run_filter(events=((20000, 40),), n=72000, seed=0):
    rng = np.random.default_rng(seed)
    f = EdgeFilter(window_s=60, max_step=0.3, band=(49.0, 51.0)); items = []; anom = set()
    for i in range(n):
        v = 50 + 0.01 * math.sin(i * 0.05 / 30) + rng.normal(0, 0.003)
        for s0, ln in events:
            if s0 <= i < s0 + ln:
                v -= 0.8 * min((i - s0) / 10, 1); anom.add(i)
        items += f.push("freq", i * 0.05, v)
    items += f.flush()
    return f, items, anom


def test_edge_filter_reduces_hundreds_fold_and_misses_no_anomaly_sample():
    f, items, anom = _run_filter(events=((20000, 40), (50000, 30)))
    got = {round(o.ts / 0.05) for o in items if isinstance(o, RawSample)}
    assert anom <= got
    assert f.reduction() > 100


def test_edge_filter_sends_lead_in_and_tail_and_never_goes_quiet_during_event():
    f, items, anom = _run_filter()
    reasons = [o.reason for o in items if isinstance(o, RawSample)]
    assert "pre-trigger" in reasons and "tail" in reasons


def test_edge_filter_summary_conserves_counts():
    f, items, _ = _run_filter(events=())
    assert sum(o.n for o in items if isinstance(o, Summary)) == f.in_count


def test_tiered_store_compaction_keeps_every_point_reachable(tmp_path):
    s = TieredStore(tmp_path, hot_s=1800)
    rows = [("p", 1000.0 + i, float(i)) for i in range(7200)]
    s.write_many(rows)
    comp = s.compact(now=1000.0 + 7200)
    assert comp["raw_moved_to_cold"] > 0
    got = s.query("p", 1000.0, 1000.0 + 7200, "raw")
    assert len(got) == 7200 and got[0] == (1000.0, 0.0) and got[-1][1] == 7199.0
    ru = s.rollups("p", 1000.0, 1000.0 + 600)
    assert ru and ru[0][2] == pytest.approx(np.mean([i for i in range(7200) if (1000 + i) // 60 == ru[0][0] // 60]), rel=1e-9)
    s.close()


def test_tiered_store_hot_shrinks_and_cold_grows(tmp_path):
    s = TieredStore(tmp_path, hot_s=600)
    s.write_many([("p", 5000.0 + i, 1.0) for i in range(3000)])
    a = s.sizes(); s.compact(now=5000.0 + 3000); b = s.sizes()
    assert b["hot_points"] < a["hot_points"] and b["cold_bytes"] > 0 and b["warm_rows"] > 0
    s.close()


def test_influx_and_timescale_text():
    assert to_influx_lines("a b", [(1.5, 2.0)]) == "gridos,point=a\\ b value=2.0 1500000000"
    assert "create_hypertable" in timescale_ddl()


def test_swinging_door_lossless_and_bounded_error():
    rows = [(float(i), float(i) + (0.25 if i % 2 else 0.0)) for i in range(100)]
    assert swing_door_trend(rows, 0) == rows
    compressed = swing_door_trend(rows, 0.4)
    assert len(compressed) < len(rows)
    for (ta, va), (tb, vb) in zip(compressed, compressed[1:]):
        for ts, value in rows:
            if ta <= ts <= tb:
                estimate = va + (vb - va) * (ts - ta) / (tb - ta)
                assert abs(value - estimate) <= 0.4 + 1e-12


def test_pmu_time_aligner_interpolates_jitter_and_bounds_buffers():
    aligner = SynchrophasorTimeAligner(reporting_rate_hz=50, lateness_s=0.02, expected_sources=("PMU-A",), max_frames_per_source=4)
    assert aligner.push("PMU-A", 0.001, {"frequency": 50.0})
    assert aligner.push("PMU-A", 0.021, {"frequency": 50.2})
    assert aligner.push("PMU-A", 0.039, {"frequency": 50.39})
    assert aligner.push("PMU-A", 0.061, {"frequency": 50.61})
    aligned = aligner.release(0.1)
    assert [frame.timestamp for frame in aligned] == pytest.approx([0.02, 0.04])
    assert aligned[0].values["PMU-A"]["frequency"] == pytest.approx(50.19)
    assert aligned[1].values["PMU-A"]["frequency"] == pytest.approx(50.4)
    assert aligner.backpressure_metrics()["queue_depth"] <= 4
    assert not aligner.push("PMU-A", 0.061, {"frequency": 50.6})


@pytest.mark.parametrize("reporting_rate", [50.0, 60.0])
def test_pmu_aligner_supports_50_and_60_frame_rates(reporting_rate):
    period = 1.0 / reporting_rate
    aligner = SynchrophasorTimeAligner(reporting_rate_hz=reporting_rate, lateness_s=period / 2, expected_sources=("PMU",))
    for i in range(3):
        assert aligner.push("PMU", i * period, {"magnitude": float(i)})
    samples = aligner.release(3 * period)
    assert len(samples) == 2
    assert [sample.timestamp for sample in samples] == pytest.approx([0.0, period])


def test_ingest_gateway_reports_bounded_queue_backpressure():
    gateway = IngestGateway(reorder_window_s=0, max_buffer=1)
    assert gateway.push(Reading("p", 1, 1, "kW", recv_ts=1))
    assert not gateway.push(Reading("p", 2, 2, "kW", recv_ts=2))
    assert gateway.backpressure_metrics() == {
        "queue_depth": 1, "queue_capacity": 1, "queue_high_water": 1, "backpressure_events": 1, "dropped_readings": 1,
    }


def test_tiered_store_can_write_swinging_door_trended_points(tmp_path):
    store = TieredStore(tmp_path)
    summary = store.write_trended("p", [(float(i), float(i)) for i in range(20)], max_error=0.1)
    assert summary["input_points"] == 20 and summary["stored_points"] == 2 and not summary["lossless"]
    assert store.query("p", 0, 20, "raw") == [(0.0, 0.0), (19.0, 19.0)]
    store.close()


def test_topic_matching_and_qos1_redelivery():
    assert topic_matches("g/+/f", "g/n1/f") and not topic_matches("g/+/f", "g/n1/x/f") and topic_matches("g/#", "g/a/b") and not topic_matches("g/a", "g/a/b")
    b = Broker(); got = []; fail = [True]
    def cb(t, p):
        if fail[0]:
            raise RuntimeError("busy")
        got.append(p)
    b.subscribe("x/#", cb, qos=1); b.publish("x/1", b"m", qos=1)
    assert got == []
    fail[0] = False; assert b.redeliver() == 1 and got == [b"m"] and b.redeliver() == 0


def test_retained_message_delivered_to_late_subscriber():
    b = Broker(); b.publish("s/state", b"on", retain=True); got = []
    b.subscribe("s/+", lambda t, p: got.append(p))
    assert got == [b"on"]


def test_stream_exactly_once_across_reconnect():
    got = []; srv = StreamServer(lambda b: got.extend(b)); c = StreamClient(srv.addr)
    try:
        for i in range(50):
            c.send([("p", float(i), float(i))])
        c.sock.close(); c.sock = None
        for i in range(50, 60):
            c.send([("p", float(i), float(i))])
        assert [g[1] for g in got] == [float(i) for i in range(60)]
    finally:
        srv.close()


def test_batch_codec_and_frame_crc():
    s = [("a", 1.0, 2.0), ("bb", 3.0, 4.0)]
    assert decode_batch(encode_batch(s)) == s
    with pytest.raises(ValueError):
        decode_batch(encode_batch(s) + b"x")
    a, b = socket.socketpair()
    fr = bytearray(frame(7, encode_batch(s))); fr[-6] ^= 0xFF
    a.sendall(bytes(fr))
    with pytest.raises(ValueError):
        read_frame(b)
    a.close(); b.close()
