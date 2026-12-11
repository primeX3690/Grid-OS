import math

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from gridos.dataplane.ingest_gateway import SynchrophasorTimeAligner
import gridos.dataplane.tsdb as tsdb
from gridos.l1_twin.powerflow import Network, ac_power_flow
import gridos.l1_twin.powerflow_sparse as powerflow_sparse
from gridos.l1_twin.powerflow_sparse import _solve_sparse_step
from gridos.l1_twin.protection_coord import BreakerFailureRelay, idmt_trip_time
from gridos.native import NATIVE_AVAILABLE, extension


def test_sparse_linear_solver_matches_reference_and_ac_powerflow():
    matrix = csr_matrix([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    rhs = np.array([1.0, 2.0, 0.5])
    expected = spsolve(matrix, rhs)
    fallbacks_before = powerflow_sparse.NATIVE_SOLVE_FALLBACKS
    got = _solve_sparse_step(matrix, -rhs)
    assert got == pytest.approx(expected, rel=1e-10, abs=1e-12)
    if NATIVE_AVAILABLE:
        assert powerflow_sparse.NATIVE_SOLVE_FALLBACKS == fallbacks_before
    net = Network.from_json("ieee14")
    dense = ac_power_flow(net, method="dense")
    sparse = ac_power_flow(net, method="sparse")
    assert np.max(np.abs(dense.v - sparse.v)) < 1e-9


def test_native_or_python_swinging_door_matches_bounded_reference():
    timestamps = np.arange(100, dtype=float) * 0.02
    values = np.sin(timestamps) + np.where(np.arange(100) % 13 == 0, 0.2, 0.0)
    compressed = tsdb.swing_door_trend(zip(timestamps, values), max_error=0.05)
    assert compressed[0] == (timestamps[0], values[0])
    assert compressed[-1] == (timestamps[-1], values[-1])
    for (t0, v0), (t1, v1) in zip(compressed, compressed[1:]):
        mask = (timestamps >= t0) & (timestamps <= t1)
        estimate = v0 + (v1 - v0) * (timestamps[mask] - t0) / (t1 - t0)
        assert np.max(np.abs(values[mask] - estimate)) <= 0.05 + 1e-12
    if extension is not None:
        native_t, native_y = extension.swinging_door_trend(timestamps, values, 0.05)
        assert list(zip(native_t, native_y)) == compressed


def test_native_or_python_pmu_alignment_for_both_grid_frequencies():
    for rate in (50.0, 60.0):
        period = 1.0 / rate
        aligner = SynchrophasorTimeAligner(rate, lateness_s=period / 2, expected_sources=("PMU",))
        for i in range(3):
            assert aligner.push("PMU", i * period, {"f": 50 + i * 0.1})
        aligned = aligner.release(3 * period)
        assert len(aligned) == 2
        assert aligned[-1].values["PMU"]["f"] == pytest.approx(50.1)


def test_native_or_python_idmt_and_breaker_failure_parity():
    current, pickup, tms = 12.0, 2.0, 0.7
    expected = tms * 0.14 / ((current / pickup) ** 0.02 - 1.0)
    assert idmt_trip_time(current, pickup, tms) == pytest.approx(expected, rel=1e-13)
    if extension is not None:
        assert extension.idmt_trip_time(current, pickup, tms, "standard_inverse") == pytest.approx(expected, rel=1e-13)
    relay = BreakerFailureRelay(0.1, ("backup",))
    assert not relay.step(True, False, 0.05)
    assert relay.step(True, False, 0.05)
    assert relay.backup_targets == ("backup",)
    if extension is not None:
        assert extension.breaker_failure_step(True, False, True, 0.05, 0.05, 0.1) == pytest.approx((0.1, True))


def test_optional_extension_status_is_boolean():
    assert isinstance(NATIVE_AVAILABLE, bool)
    assert NATIVE_AVAILABLE == (extension is not None)
    assert math.isinf(idmt_trip_time(1.0, 1.0))
