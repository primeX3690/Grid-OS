"""Rust vs Python for Newton-Raphson (Jacobian assembly + whole inner loop) and WLS state estimation.

    python tools/benchmark_nr_se.py            # needs the extension: cd rust_core && maturin develop --release
Writes outputs/rust_nr_se_benchmark.json. Wall-clock, best of 3, same inputs for both backends (GRIDOS_DISABLE_NATIVE toggles the Python path).
Without the extension the script says so and records nothing: no speed-up is claimed.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridos import native_bridge as nb                                   # noqa: E402
from gridos.l1_twin import powerflow_sparse as ps                        # noqa: E402
from gridos.l1_twin.powerflow import ac_power_flow                       # noqa: E402
from gridos.l1_twin.synthetic_grid import make_network                   # noqa: E402
from gridos.l4_ai.state_estimation import Estimator, full_measurement_set  # noqa: E402


def best(fn, repeat=3):
    out = []
    for _ in range(repeat):
        t = time.perf_counter(); r = fn(); out.append(time.perf_counter() - t)
    return min(out), r


def both(fn):
    os.environ.pop("GRIDOS_DISABLE_NATIVE", None)
    t_rust, r_rust = best(fn)
    os.environ["GRIDOS_DISABLE_NATIVE"] = "1"
    try:
        t_py, r_py = best(fn)
    finally:
        os.environ.pop("GRIDOS_DISABLE_NATIVE", None)
    return t_rust, t_py, r_rust, r_py


def main() -> None:
    if not nb.has("nr_solve_polar"):
        print("gridos_native not built: nothing to compare (cd rust_core && maturin develop --release)")
        return
    rows = {}
    for n in (2000, 20000, 100000):
        net = make_network(n)
        Y, *_ = ps.build_ybus_sparse(net)
        bt = net.bus[:, 1].astype(int)
        pv, pq = np.where(bt == 2)[0], np.where(bt == 1)[0]
        V, S = np.ones(net.n, complex), np.zeros(net.n, complex)
        tj_r, tj_p, (Jr, _), (Jp, _) = both(lambda: nb.nr_jacobian(Y, V, S, pv, pq))
        tn_r, tn_p, a, b = both(lambda: ps.ac_power_flow_sparse(net, max_iter=15))
        rows[f"nr_{n}_buses"] = {"jacobian_rust_s": tj_r, "jacobian_python_s": tj_p, "jacobian_max_diff": float(abs(Jr - Jp).max()),
                                 "full_power_flow_rust_s": tn_r, "full_power_flow_python_s": tn_p, "voltage_max_diff": float(np.max(np.abs(a.v - b.v)))}
    for n, with_py in ((300, True), (1000, True), (20000, False)):
        net = make_network(n)
        pf = ac_power_flow(net)
        ms = full_measurement_set(net, pf.v, rng=np.random.default_rng(1))
        t_r, r_r = best(lambda: Estimator(net, "rust").estimate(ms), 2)
        row = {"measurements": len(ms), "rust_s": t_r}
        if with_py:
            t_p, r_p = best(lambda: Estimator(net, "python").estimate(ms), 1)
            row.update({"python_s": t_p, "speedup": t_p / t_r, "state_max_diff": float(np.max(np.abs(r_r.v - r_p.v)))})
        else:
            row["python_s"] = "not run (dense n x n path)"
        rows[f"wls_{n}_buses"] = row
    report = {"environment": {"python": sys.version.split()[0], "platform": platform.platform()}, "results": rows,
              "note": "Full power flow time is dominated by the sparse LU (SuperLU in the Python path, rust_core/sparse.rs in the Rust path); the Rust gain there is the Jacobian "
                      "assembly and per-iteration overhead, not a faster factorisation."}
    out = ROOT / "outputs" / "rust_nr_se_benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
