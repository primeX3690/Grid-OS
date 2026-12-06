import json
from pathlib import Path
import numpy as np
import pytest
from gridos.l1_twin.powerflow import (Network, PowerFlowError, ac_power_flow, dc_power_flow, islands,
                                      loadability_margin, n_minus_1, REF, B_TYPE)

CASES = Path(__file__).parents[1] / "src/gridos/l1_twin/cases"


@pytest.mark.parametrize("case,tol_v", [("ieee14", 1e-9), ("ieee30", 1e-9), ("ieee118", 1e-5), ("ieee300", 1e-4)])
def test_ac_matches_pandapower_reference(case, tol_v):
    ref = json.loads((CASES / f"{case}.json").read_text())
    net = Network.from_json(case)
    r = ac_power_flow(net)
    assert np.abs(r.vm - np.array(ref["ref_vm"])).max() < tol_v
    slack = int(np.where(net.bus[:, B_TYPE] == REF)[0][0])
    va = r.va_deg - r.va_deg[slack]
    rva = np.array(ref["ref_va_deg"]) - ref["ref_va_deg"][slack]
    assert np.abs(va - rva).max() < 0.02


def test_power_balance_and_losses():
    net = Network.from_json("ieee30")
    r = ac_power_flow(net)
    gen_p = net.gen[:, 1].sum() - net.gen[0, 1] + r.slack_p_mw if net.gen.shape[0] else 0
    assert r.loss_mw > 0 and r.loss_mw == pytest.approx(gen_p - net.bus[:, 2].sum(), rel=1e-3)


def test_dc_approximates_ac():
    net = Network.from_json("ieee30")
    r = ac_power_flow(net); _, fl = dc_power_flow(net)
    assert np.corrcoef(fl, r.p_from)[0, 1] > 0.99


def test_n_minus_1_flags_islanding_and_runs_all_branches():
    net = Network.from_json("ieee30")
    rows = n_minus_1(net)
    assert len(rows) == 41 and any(x["status"] == "islanding" for x in rows)
    assert all(x["status"] in ("secure", "violation", "islanding", "diverged") for x in rows)


def test_overload_detected_after_load_growth():
    net = Network.from_json("ieee30").scale_load(2.2)
    r = ac_power_flow(net)
    assert np.nanmax(r.loading_pct) > 100


def test_loadability_margin_ordering():
    m = loadability_margin(Network.from_json("ieee30"))
    assert 1.0 <= m["secure_k"] <= m["collapse_k"]


def test_nonconvergence_is_reported():
    with pytest.raises(PowerFlowError):
        ac_power_flow(Network.from_json("ieee14").scale_load(30.0))


def test_island_counter():
    net = Network.from_json("ieee14")
    assert islands(net) == 1
