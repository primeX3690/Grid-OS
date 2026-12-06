"""Measure optional Rust kernels against the preserved Python/SciPy paths."""
from __future__ import annotations

import json
import math
import platform
import shutil
import statistics
import sys
import timeit
from pathlib import Path

import numpy as np
from scipy.sparse import diags

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gridos.dataplane.tsdb as tsdb
import gridos.l1_twin.powerflow_sparse as powerflow_sparse
from gridos.l1_twin.protection_coord import idmt_trip_time
from gridos.native import NATIVE_AVAILABLE, extension
from gridos.l1_twin.powerflow_sparse import _solve_sparse_step


def median_ns(function, number: int, repeat: int = 5) -> float:
    return statistics.median(timeit.repeat(function, number=number, repeat=repeat)) * 1e9 / number


def main() -> None:
    timestamps = np.arange(1000, dtype=np.float64) * 0.02
    values = np.sin(timestamps) + 0.02 * np.cos(timestamps * 7)
    points = list(zip(timestamps.tolist(), values.tolist()))
    original_native = tsdb._native
    tsdb._native = None
    try:
        python_sdt_ns = median_ns(lambda: tsdb.swing_door_trend(points, 0.01), 20, 3)
    finally:
        tsdb._native = original_native
    sdt_native_ns = None
    if extension is not None:
        sdt_native_ns = median_ns(lambda: extension.swing_door_trend(timestamps, values, 0.01), 20, 3)

    def python_idmt() -> float:
        current, pickup = 12.0, 2.0
        multiple = current / pickup
        return 0.7 * 0.14 / (multiple ** 0.02 - 1.0)

    python_idmt_ns = median_ns(python_idmt, 20_000)
    native_idmt_ns = median_ns(lambda: extension.idmt_trip_time(12.0, 2.0, 0.7, "standard_inverse"), 20_000) if extension else None

    size = 300
    matrix = diags((-np.ones(size - 1), np.full(size, 4.0), -np.ones(size - 1)), (-1, 0, 1), format="csr")
    rhs = np.ones(size, dtype=np.float64)
    original_solver_native = powerflow_sparse._native
    powerflow_sparse._native = None
    try:
        python_solver_ns = median_ns(lambda: _solve_sparse_step(matrix, -rhs), 50, 3)
    finally:
        powerflow_sparse._native = original_solver_native
    native_solver_ns = None
    if extension is not None:
        native_solver_ns = median_ns(
            lambda: extension.solve_csr_bicgstab(
                matrix.data, matrix.indices.astype(np.int64), matrix.indptr.astype(np.int64),
                rhs, 1e-10, 2000,
            ),
            50, 3,
        )

    kernels = {
        "swinging_door": {"python_ns_per_call": python_sdt_ns, "native_ns_per_call": sdt_native_ns},
        "idmt_trip_time": {"python_ns_per_call": python_idmt_ns, "native_ns_per_call": native_idmt_ns},
        "sparse_csr_solve": {"python_ns_per_call": python_solver_ns, "native_ns_per_call": native_solver_ns},
    }
    for result in kernels.values():
        result["speedup"] = result["python_ns_per_call"] / result["native_ns_per_call"] if result["native_ns_per_call"] else None
    report = {
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "rust_toolchain_available": bool(shutil.which("cargo") and shutil.which("maturin")),
        "native_extension_available": NATIVE_AVAILABLE,
        "method": "median perf_counter wall time; ns per call; speedup is Python latency / native latency",
        "kernels": kernels,
        "note": None if NATIVE_AVAILABLE else "Native extension unavailable; Python/SciPy fallback timings are recorded and no speedup is claimed.",
    }
    output = ROOT / "outputs" / "rust_benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
