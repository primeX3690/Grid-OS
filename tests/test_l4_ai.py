import numpy as np
from gridos.common.types import Priority
from gridos.l4_ai.dispatch import merit_order_dispatch, plan_storage
from gridos.l1_twin.components import Battery
from gridos.sim.scenarios import black_start, build_demo_area, synthetic_inertia


def test_synthetic_inertia_improves_nadir_rocof_and_shedding():
    off, on = synthetic_inertia(False), synthetic_inertia(True)
    assert on["nadir_hz"] > off["nadir_hz"] + 0.3
    assert on["max_rocof"] < off["max_rocof"] * 0.7
    assert len(on["ufls_events"]) <= len(off["ufls_events"])


def test_ufls_never_sheds_critical():
    off = synthetic_inertia(False)
    assert off["ufls_events"]                     # scenario is harsh enough to trigger it
    a = build_demo_area()
    from gridos.l4_ai.controllers import UnderFrequencyLoadShedding
    a.f = 48.0
    u = UnderFrequencyLoadShedding()
    for _ in range(20): u.step(a, 0.1)
    assert all(l.connected for l in a.loads if l.priority == Priority.CRITICAL)
    assert any(not l.connected for l in a.loads)


def test_black_start_restores_everything_without_collapse():
    rep = black_start()["report"]
    assert rep.completed and rep.restored_fraction == 1.0
    assert rep.f_min > 48.5 and rep.f_max < 51.0
    order = [e[2] for e in rep.events if e[1] == "PICKUP"]
    assert order[0].startswith("hospital")                         # critical first
    assert max(i for i, s in enumerate(order) if "CRITICAL" in s) < min(i for i, s in enumerate(order) if "DEFERRABLE" in s)


def test_merit_order_and_curtailment():
    a = build_demo_area()
    r = merit_order_dispatch(a, 100.0)
    assert r["unserved_mw"] == 0 and r["curtailed_mw"] > 0
    assert sum(g.p_set for g in a.generators if g.synchronous) >= sum(g.p_min for g in a.generators if g.synchronous)


def test_storage_lp_charges_low_discharges_high():
    b = Battery("b", 100, 25, soc=0.2)
    price = np.array([20, 20, 20, 20, 80, 90, 85, 30.0] * 3)
    p = plan_storage(b, price)
    assert p["net_revenue"] > 0
    assert p["charge_mw"][:4].sum() > p["charge_mw"][4:7].sum()
    assert p["discharge_mw"][4:7].sum() > p["discharge_mw"][:4].sum()
    assert p["soc"].min() >= b.soc_min - 1e-6 and p["soc"].max() <= b.soc_max + 1e-6
