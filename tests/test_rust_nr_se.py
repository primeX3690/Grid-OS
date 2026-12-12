"""Newton-Raphson Jacobian / NR loop and WLS state estimation in rust_core vs. the Python reference, plus the automatic fallback.

Tests marked ``needs_rust`` skip when ``gridos_native`` is not built (plain ``pip install -e .``); the fallback tests always run.
"""
import time

import numpy as np
import pytest
from dataclasses import replace

from gridos import native_bridge as nb
from gridos.l1_twin import powerflow_sparse as ps
from gridos.l1_twin.powerflow import Network, ac_power_flow
from gridos.l1_twin.synthetic_grid import make_network
from gridos.l4_ai.state_estimation import Estimator, Meas, Unobservable, full_measurement_set

needs_rust = pytest.mark.skipif(not nb.has("nr_solve_polar"), reason="rust_core (gridos_native) not built")


def _types(net):
    bt = net.bus[:, 1].astype(int)
    return np.where(bt == 2)[0], np.where(bt == 1)[0]


@pytest.fixture
def python_only(monkeypatch):
    monkeypatch.setenv("GRIDOS_DISABLE_NATIVE", "1")


# ------------------------------------------------------------------------------------------------ Jacobian + NR
@needs_rust
@pytest.mark.parametrize("case", ["ieee118", "ieee300"])
def test_rust_jacobian_equals_the_scipy_assembly(case, monkeypatch):
    net = Network.from_json(case)
    Y, *_ = ps.build_ybus_sparse(net)
    rng = np.random.default_rng(4)
    V = (1 + rng.normal(0, 0.03, net.n)) * np.exp(1j * rng.normal(0, 0.2, net.n))         # a non-flat operating point
    S = rng.normal(0, 0.5, net.n) + 1j * rng.normal(0, 0.2, net.n)
    pv, pq = _types(net)
    J, F = nb.nr_jacobian(Y, V, S, pv, pq)
    monkeypatch.setenv("GRIDOS_DISABLE_NATIVE", "1")
    J2, F2 = nb.nr_jacobian(Y, V, S, pv, pq)
    assert J.shape == J2.shape == (len(pv) + 2 * len(pq),) * 2
    assert abs(J - J2).max() < 1e-12 * max(1.0, abs(J2).max()) and np.max(np.abs(F - F2)) < 1e-12


@needs_rust
@pytest.mark.parametrize("case,qlim", [("ieee118", True), ("ieee300", False), ("synthetic2000", True)])
def test_rust_nr_loop_matches_python_solution_and_iteration_count(case, qlim, monkeypatch):
    net = make_network(2000) if case == "synthetic2000" else Network.from_json(case)
    r = ps.ac_power_flow_sparse(net, enforce_q_lims=qlim)
    assert ps.NR_BACKEND == "rust"
    monkeypatch.setenv("GRIDOS_DISABLE_NATIVE", "1")
    p = ps.ac_power_flow_sparse(net, enforce_q_lims=qlim)
    assert ps.NR_BACKEND == "python"
    assert r.iterations == p.iterations and np.max(np.abs(r.v - p.v)) < 1e-9


@needs_rust
def test_rust_and_python_fail_the_same_way(monkeypatch):
    from gridos.l1_twin.powerflow import PowerFlowError
    net = Network.from_json("ieee300")                     # Q-limit switching on this case does not converge in either backend
    with pytest.raises(PowerFlowError, match="did not converge"):
        ps.ac_power_flow_sparse(net, enforce_q_lims=True)
    monkeypatch.setenv("GRIDOS_DISABLE_NATIVE", "1")
    with pytest.raises(PowerFlowError, match="did not converge"):
        ps.ac_power_flow_sparse(net, enforce_q_lims=True)


@needs_rust
def test_rust_kernels_validate_their_inputs():
    import gridos_native as g
    Y, *_ = ps.build_ybus_sparse(Network.from_json("ieee14"))
    re, im, idx, ptr = nb._csr_args(Y)
    v = np.ones(14); z = np.zeros(14)
    with pytest.raises(ValueError):
        g.nr_jacobian_csr((re, im, idx, ptr[:-1]), v, z, z, z, np.array([1], np.int64), np.array([2], np.int64))
    with pytest.raises(ValueError):
        g.nr_jacobian_csr((re, im, idx, ptr), v, z, z, z, np.array([99], np.int64), np.array([2], np.int64))
    bad = re.copy(); bad[0] = np.nan
    with pytest.raises(ValueError):
        g.nr_solve_polar((bad, im, idx, ptr), z, z, v, z, np.array([1], np.int64), np.array([2], np.int64), 1e-8, 10)
    with pytest.raises(ValueError):
        g.nr_solve_polar((re, im, idx, ptr), z, z, v, z, np.array([1], np.int64), np.array([2], np.int64), -1.0, 10)


@needs_rust
def test_rust_nr_reports_non_convergence_like_python():
    net = Network.from_json("ieee118")
    heavy = net.copy()
    heavy.bus[:, 2] *= 6.0                                                    # far beyond the loadability limit
    heavy.bus[:, 3] *= 6.0
    from gridos.l1_twin.powerflow import PowerFlowError
    with pytest.raises(PowerFlowError):
        ps.ac_power_flow_sparse(heavy, max_iter=10)


def test_power_flow_falls_back_to_python_when_rust_is_absent(python_only):
    r = ps.ac_power_flow_sparse(Network.from_json("ieee118"))
    assert ps.NR_BACKEND == "python" and r.converged and nb.nr_solve(None, None, None, [], [], 1e-8, 1) is None
    assert np.max(np.abs(r.v - ac_power_flow(Network.from_json("ieee118")).v)) < 1e-8


# ------------------------------------------------------------------------------------------------ WLS state estimation
@needs_rust
@pytest.mark.parametrize("case", ["ieee14", "ieee118"])
def test_rust_wls_equals_python_wls(case):
    n = Network.from_json(case)
    pf = ac_power_flow(n)
    ms = full_measurement_set(n, pf.v, rng=np.random.default_rng(7))
    r, p = Estimator(n, "rust").estimate(ms), Estimator(n, "python").estimate(ms)
    assert np.max(np.abs(r.v - p.v)) < 1e-9 and r.iterations == p.iterations
    assert r.j_value == pytest.approx(p.j_value, rel=1e-8) and r.bad_data_suspected == p.bad_data_suspected


@needs_rust
def test_rust_wls_bad_data_and_unobservability_behave_like_python():
    n = Network.from_json("ieee14")
    pf = ac_power_flow(n)
    ms = full_measurement_set(n, pf.v, rng=np.random.default_rng(3))
    k = next(i for i, m in enumerate(ms) if m.kind == "pf" and m.idx == 5)
    ms[k] = replace(ms[k], value=ms[k].value + 0.6)
    a, b = Estimator(n, "rust").estimate(ms), Estimator(n, "python").estimate(ms)
    assert [(m.kind, m.idx) for m in a.removed] == [(m.kind, m.idx) for m in b.removed] == [("pf", 5)]
    assert np.max(np.abs(a.v - b.v)) < 1e-9
    for ms_bad in ([Meas("vm", 0, 1.0, 0.01), Meas("p", 3, -0.4, 0.01)],                       # far too few
                   [Meas("vm", i, 1.0, 0.01) for i in range(14)] * 3):                          # many, but no angle information
        with pytest.raises(Unobservable):
            Estimator(n, "rust").estimate(ms_bad)
        with pytest.raises(Unobservable):
            Estimator(n, "python").estimate(ms_bad)


@needs_rust
def test_rust_wls_handles_a_network_the_dense_path_cannot():
    net = make_network(5000)
    pf = ac_power_flow(net)
    ms = full_measurement_set(net, pf.v, rng=np.random.default_rng(1))
    t = time.perf_counter()
    r = Estimator(net).estimate(ms)
    el = time.perf_counter() - t
    assert r.converged and np.sqrt(np.mean((r.vm - np.abs(pf.v)) ** 2)) < 2e-3 and not r.bad_data_suspected
    assert el < 60.0, f"5000-bus WLS took {el:.1f}s"


def test_estimator_falls_back_to_python_and_refuses_a_missing_rust_backend(python_only):
    n = Network.from_json("ieee14")
    est = Estimator(n)
    assert est.backend == "python"
    pf = ac_power_flow(n)
    assert np.max(np.abs(est.estimate(full_measurement_set(n, pf.v, noise=False)).v - pf.v)) < 1e-9
    with pytest.raises(RuntimeError):
        Estimator(n, backend="rust")
    with pytest.raises(ValueError):
        Estimator(n, backend="gpu")
