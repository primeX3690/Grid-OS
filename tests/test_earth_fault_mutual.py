"""Zero-sequence mutual coupling of parallel lines in the ground-distance study."""
import importlib.util
import sys
from pathlib import Path

import pytest
from gridos.l1_twin import ne39
from gridos.l1_twin.earth_fault import GroundFaultModel, add_parallel_circuit, ground_line_study, mutual_coupling_study

KINDS = ne39.branch_kinds()
LINE = [k for k in range(46) if KINDS[k] == "line"][3]


def test_default_is_unchanged_and_ratio_zero_is_the_uncoupled_model():
    net = ne39.load()
    a = ground_line_study(net, step=0.1, lines=[LINE, 5])
    b = ground_line_study(net, step=0.1, lines=[LINE, 5])
    assert a == b
    n2, k2, new = add_parallel_circuit(net, LINE, KINDS)
    r = mutual_coupling_study(n2, LINE, k2, z0m_ratio=1e-9, step=0.1)
    assert r["mutual_k0_only"] == r["no_mutual_model"] == r["mutual_compensated"]


def test_mutual_term_misleads_the_relay_and_compensation_removes_it():
    net = ne39.load()
    n2, k2, new = add_parallel_circuit(net, LINE, KINDS)
    for k in (LINE, new):                                          # both circuits behave the same
        r = mutual_coupling_study(n2, k, k2, z0m_ratio=1.5, step=0.1)
        assert r["no_mutual_model"]["max_abs_error_pct"] < 1.0
        assert r["mutual_k0_only"]["max_abs_error_pct"] > 5.0      # uncompensated: the parallel circuit's residual current corrupts the measurement
        assert r["mutual_compensated"]["max_abs_error_pct"] < 1.0  # k0 + km: exact for a bolted fault on a homogeneous double circuit


def test_z0m_ratio_must_keep_the_matrix_positive_definite():
    net = ne39.load()
    with pytest.raises(ValueError):
        GroundFaultModel(net, z0_ratio=3.0, z0m_ratio=3.0)
    with pytest.raises(ValueError):
        GroundFaultModel(net, z0m_ratio=-0.1)


def test_a_reversed_parallel_line_gives_the_same_apparent_impedance():
    net = ne39.load()
    n2, k2, new = add_parallel_circuit(net, LINE, KINDS)
    from gridos.l1_twin.powerflow import F_BUS, T_BUS
    n3 = n2.copy()
    n3.branch[new, [F_BUS, T_BUS]] = n2.branch[new, [T_BUS, F_BUS]]      # second circuit stored t->f
    a = GroundFaultModel(n2, kinds=k2, z0m_ratio=1.5).apparent_ground(LINE, 0.4, "f", 0.0, True, True)[0]
    b = GroundFaultModel(n3, kinds=k2, z0m_ratio=1.5).apparent_ground(LINE, 0.4, "f", 0.0, True, True)[0]
    assert abs(a - b) < 1e-6 * abs(a)
