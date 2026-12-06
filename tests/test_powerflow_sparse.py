import json
import time
import numpy as np
import pytest
from importlib import resources
from gridos.l1_twin.powerflow import Network, ac_power_flow, n_minus_1, PowerFlowError, BR_STATUS
from gridos.l1_twin.powerflow_sparse import SPARSE_THRESHOLD


def _ref(name):
    return json.loads((resources.files("gridos.l1_twin") / "cases" / f"{name}.json").read_text())


@pytest.mark.parametrize("name", ["ieee14", "ieee30", "ieee118", "ieee300"])
def test_sparse_equals_dense(name):
    n = Network.from_json(name)
    a, b = ac_power_flow(n, method="dense"), ac_power_flow(n, method="sparse")
    assert np.abs(a.v - b.v).max() < 1e-9
    assert abs(a.loss_mw - b.loss_mw) < 1e-6 and abs(a.slack_p_mw - b.slack_p_mw) < 1e-6


def test_sparse_q_limits_match_dense():
    n = Network.from_json("ieee118").scale_load(1.25)
    a, b = ac_power_flow(n, method="dense", enforce_q_lims=True), ac_power_flow(n, method="sparse", enforce_q_lims=True)
    assert sorted(a.pv_to_pq) == sorted(b.pv_to_pq)
    assert np.abs(a.vm - b.vm).max() < 1e-8


@pytest.mark.parametrize("name,tol", [("pegase1354", 1e-9), ("pegase2869", 1e-9), ("pegase9241", 1e-9)])
def test_large_cases_match_pandapower(name, tol):
    d, n = _ref(name), Network.from_json(name)
    assert n.n >= SPARSE_THRESHOLD
    t0 = time.time()
    r = ac_power_flow(n)                       # auto -> sparse
    assert time.time() - t0 < 30
    assert np.abs(r.vm - np.array(d["ref_vm"])).max() < tol
    assert np.abs(r.va_deg - np.array(d["ref_va_deg"])).max() < 1e-7


def test_auto_dispatch_uses_sparse_for_large(monkeypatch):
    import gridos.l1_twin.powerflow_sparse as ps
    calls = []
    orig = ps.ac_power_flow_sparse
    monkeypatch.setattr(ps, "ac_power_flow_sparse", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    ac_power_flow(Network.from_json("pegase1354"))
    ac_power_flow(Network.from_json("ieee30"))
    assert calls == [1]


def test_n_minus_1_on_large_case_runs_and_flags_islanding():
    n = Network.from_json("pegase1354")
    base = ac_power_flow(n)
    sub = n.copy()
    rows = n_minus_1(sub.with_derived_ratings(), base=None)[:25]
    assert len(rows) == 25 and {r["status"] for r in rows} <= {"secure", "violation", "islanding", "diverged"}


def test_sparse_reports_non_convergence():
    n = Network.from_json("pegase1354").scale_load(8.0)
    with pytest.raises(PowerFlowError):
        ac_power_flow(n)
