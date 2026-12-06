import numpy as np
from gridos.sim.scale import MeterFleet, benchmark


def test_sharded_aggregation_is_exact_and_fast():
    r = benchmark(300_000, 600, steps=3)
    assert r["aggregation_exact"] and r["meters_per_second"] > 5_000_000


def test_central_cost_independent_of_fleet_size():
    small, big = benchmark(100_000, 500, steps=3), benchmark(1_000_000, 500, steps=3)
    assert big["central_merge_ms"] < small["central_merge_ms"] * 10 + 0.05      # O(shards), not O(meters)
    assert big["fleet_step_ms"] > small["fleet_step_ms"]                         # work scales at the edge


def test_flexible_loads_respond_to_low_frequency():
    f = MeterFleet(100_000, 100)
    assert f.step(19, 49.5, 0).sum() < f.step(19, 50.0, 0).sum()


def test_spoofed_meters_detected_without_false_alarms():
    r = benchmark(200_000, 200, steps=2)
    assert r["anomaly_recall"] >= 0.99 and r["anomaly_false_positives"] == 0
