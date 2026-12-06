import numpy as np
import pytest

from gridos.l1_twin.smart_meter import SmartMeter, apparent_reading
from gridos.l2_mesh.crypto import Identity
from gridos.l2_mesh.dag import Tx
from gridos.l2_mesh.tamper_ledger import DisconnectPolicy, TamperLedger
from gridos.l4_ai.phase_balance import Load, balance, copper_loss_factor, neutral_current, phase_currents, phase_theft_screen, unbalance_pct
from gridos.l4_ai.reactive import BankController, kvar_needed, loss_ratio, pf, resonance_order, statcom_setpoint
from gridos.l5_intel.billing_anomaly import ConsumptionModel
from gridos.l5_intel.differential import GridTree, Node, analyse, line_balance, technical_loss_kwh
from gridos.l5_intel.settlement import Tariff, measure_and_verify, prosumer_bill


# ---------------------------------------------------------------- meters and ledger
def test_each_detector_fires_once_per_episode():
    m = SmartMeter("M")
    for t in range(30):
        m.sample(float(t), cover_closed=not (5 <= t < 10), b_mT=500 if 15 <= t < 20 else 1, i_phase_a=10, i_neutral_a=4 if 22 <= t < 26 else 10, p_w=-100 if 27 <= t < 29 else 2000)
    assert [e.kind for e in m.events] == ["cover_open", "magnet", "bypass", "reverse"]
    m2 = SmartMeter("M2")
    for t in (0, 100, 200):
        m2.power_down(float(t))
    assert [e.kind for e in m2.events] == ["power_cycle"]


def test_small_neutral_difference_and_small_field_are_not_tamper():
    m = SmartMeter("M")
    for t in range(10):
        m.sample(float(t), True, 20.0, 10.0, 9.5, 2000.0)
    assert m.events == []


def test_tampered_reading_helper():
    assert apparent_reading(100.0, magnet_slow=0.3) == pytest.approx(70.0)


def test_ledger_records_and_detects_an_insider_edit():
    tl = TamperLedger(); tl.enrol(Identity("M-1")); m = SmartMeter("M-1")
    m.sample(0.0, False, 1.0, 10.0, 10.0, 2000.0); m.sample(1.0, True, 600.0, 10.0, 10.0, 2000.0)
    for e in m.events:
        tl.record(e)
    assert len(tl.events_of("M-1")) == 2 and tl.verify_all() == []
    tid = tl.ids[0]; tx = tl.ledger.txs[tid]
    tl.ledger.txs[tid] = Tx(tx.tx_id, tx.issuer, tx.parents, tx.kind, {**tx.payload, "kind": "none"}, tx.ts, tx.sig, tx.seq)
    assert tl.verify_all() == [tid]


def test_disconnect_policy_never_cuts_protected_or_single_indicator():
    from gridos.l1_twin.smart_meter import TamperEvent
    ev = [TamperEvent("M", 10.0, "magnet", {}), TamperEvent("M", 20.0, "bypass", {})]
    pol = DisconnectPolicy(protected={"M-h"})
    assert pol.may_request("M", "residential", ev, 100.0)[0]
    assert not pol.may_request("M-h", "residential", ev, 100.0)[0] and not pol.may_request("M", "hospital", ev, 100.0)[0]
    assert not pol.may_request("M", "residential", ev[:1], 100.0)[0]
    assert not pol.may_request("M", "residential", ev, 100000.0)[0]                 # evidence too old


# ---------------------------------------------------------------- differential
def _tree_and_energy(theft=0.0, seed=0):
    t = GridTree(); t.add(Node("sub", None, 0.2, r_ohm=0.6, kv=11, pf=0.9))
    for f in range(2):
        t.add(Node(f"f{f}", "sub", 0.5, r_ohm=1.2, kv=11, pf=0.9))
        for d in range(6):
            t.add(Node(f"d{f}{d}", f"f{f}", 1.0))
    N = 96 * 7; rng = np.random.default_rng(seed)
    dt = {f"d{f}{d}": 40 + 15 * np.sin(np.linspace(0, 14 * np.pi, N)) + rng.normal(0, 1, N) for f in range(2) for d in range(6)}
    e = dict(dt)
    for f in range(2):
        ein = sum(dt[f"d{f}{d}"] for d in range(6)); e[f"f{f}"] = ein + technical_loss_kwh(ein, t.nodes[f"f{f}"], 0.25) + (theft if f == 1 else 0.0)
    s = sum(e[f"f{f}"] for f in range(2)); e["sub"] = s + technical_loss_kwh(s, t.nodes["sub"], 0.25)
    return t, e


def test_technical_loss_is_quadratic_in_energy():
    n = Node("x", r_ohm=1.0, kv=11, pf=0.9)
    a = technical_loss_kwh(np.array([100.0]), n, 0.25)[0]; b = technical_loss_kwh(np.array([200.0]), n, 0.25)[0]
    assert b == pytest.approx(4 * a, rel=1e-9)


def test_clean_grid_has_no_finding_and_a_big_theft_is_localised_to_its_span():
    t, e = _tree_and_energy(0.0)
    assert analyse(t, e) == []
    t, e = _tree_and_energy(8.0)
    r = analyse(t, e)
    assert [f.node for f in r] == ["f1"] and "f1 ->" in r[0].span
    assert r[0].technical_loss_kwh > 0 and r[0].ratio > 3


def test_small_theft_is_below_meter_resolution_and_stays_unflagged():
    t, e = _tree_and_energy(1.5)
    assert analyse(t, e) == []                                                  # 0.6 % of the feeder: inside the class-0.5/1.0 uncertainty


def test_substation_to_substation_balance_subtracts_technical_loss():
    big = line_balance(100.0, 80.0, 2.0, 33.0, 0.9, 1.0)
    assert big["alert"] and big["unexplained_kwh"] == pytest.approx(big["gap_kwh"] - big["technical_loss_kwh"])
    ok = line_balance(100.0, 99.9, 2.0, 33.0, 0.9, 1.0, 0.5, 0.5)
    assert not ok["alert"]


# ---------------------------------------------------------------- billing / settlement
def _consumption(seed=1):
    rng = np.random.default_rng(seed); n = 365
    temp = 26 + 10 * np.sin(2 * np.pi * (np.arange(n) - 100) / 365) + rng.normal(0, 1.5, n); wd = np.arange(n) % 7
    kwh = 20000 + 900 * np.maximum(temp - 24, 0) + 300 * (wd < 5) + rng.normal(0, 250, n)
    return temp, wd, kwh


def test_billing_anomaly_alarms_on_a_drop_in_hot_weather_and_not_on_a_healthy_year():
    temp, wd, kwh = _consumption()
    m = ConsumptionModel().fit(temp[:300], wd[:300], kwh[:300])
    assert m.detect(temp[300:], wd[300:], kwh[300:])["first_alarm_day"] is None
    drop = kwh[300:].copy(); drop[25:] *= 0.8
    det = m.detect(temp[300:], wd[300:], drop)
    assert det["first_alarm_day"] is not None and det["first_alarm_day"] >= 25
    outage = np.zeros(len(drop), bool); outage[25:] = True
    assert m.detect(temp[300:], wd[300:], drop, outage_days=outage)["first_alarm_day"] is None      # a logged outage explains the drop


def test_expected_consumption_rises_with_temperature():
    temp, wd, kwh = _consumption()
    m = ConsumptionModel().fit(temp, wd, kwh)
    assert m.expected(np.array([42.0]), np.array([2]))[0] > m.expected(np.array([26.0]), np.array([2]))[0] + 10000


def test_shared_savings_pays_only_on_significant_savings():
    rng = np.random.default_rng(1); n, m = 24, 12
    mk = lambda k: np.column_stack([np.ones(k), rng.uniform(50, 100, k), rng.uniform(20, 45, k)])
    X, Xr = mk(n), mk(m); beta = np.array([100.0, 3.0, 2.0])
    y = X @ beta + rng.normal(0, 12, n); yr = Xr @ beta + rng.normal(0, 12, m)
    big = measure_and_verify(X, y, Xr, yr * 0.94, 7.0, 0.15)
    none = measure_and_verify(X, y, Xr, yr * 0.995, 7.0, 0.15)
    assert big["significant"] and big["fee"] > 0 and big["payable_units"] == pytest.approx(big["saving_units"] - big["uncertainty_units"])
    assert not none["significant"] and none["fee"] == 0.0
    assert measure_and_verify(X, y, Xr, yr * 0.94, 7.0, 0.15, cap=1.0)["fee"] == 1.0


def test_prosumer_bills_are_decimal_exact_and_modes_differ_sensibly():
    imp = [0.2] * 17 + [1.8] * 5 + [0.2] * 2; exp = [0.0] * 8 + [2.5] * 8 + [0.0] * 8
    nb = prosumer_bill(imp, exp, Tariff(), "net_billing"); nm = prosumer_bill(imp, exp, Tariff(), "net_metering")
    assert str(nb["total"]).count(".") == 1 and nb["total"] == nb["energy_charge"] + nb["fixed"]
    assert nm["total"] < nb["total"]                                            # offsetting at the import price beats crediting exports at the lower credit
    with pytest.raises(ValueError):
        prosumer_bill([1.0], [1.0, 2.0], Tariff())
    zero = prosumer_bill([0.0] * 24, [0.0] * 24, Tariff())
    assert zero["total"] == Tariff().fixed_monthly


# ---------------------------------------------------------------- phase / reactive
def test_phase_metrics_and_balancing():
    assert unbalance_pct([60, 60, 60]) == 0 and neutral_current([60, 60, 60]) == pytest.approx(0, abs=1e-9) and copper_loss_factor([60, 60, 60]) == pytest.approx(1.0)
    L = [Load("a", 30, 0), Load("b", 32, 0), Load("c", 25, 1), Load("d", 20, 1), Load("e", 40, 2, movable=False), Load("f", 31, 2)]
    r = balance(L)
    assert r["unbalance_before_pct"] == pytest.approx(24.157, abs=0.01) and r["unbalance_after_pct"] < 5
    assert r["neutral_after_a"] < 0.3 * r["neutral_before_a"] and r["loss_factor_after"] < r["loss_factor_before"]
    assert sum(r["before"]) == pytest.approx(sum(r["after"])) and len(r["moves"]) <= 4
    assert all(l.phase == 2 for l in L if l.name == "e")                        # the immovable load stays


def test_without_movable_loads_nothing_moves_and_the_limit_is_stated():
    r = balance([Load("a", 62, 0, movable=False), Load("b", 45, 1, movable=False), Load("c", 71, 2, movable=False)])
    assert r["moves"] == [] and r["limit"]


def test_dwell_time_and_move_budget_are_respected():
    L = [Load(f"l{i}", 10 + i, 0) for i in range(6)]
    r = balance(L, max_moves=2)
    assert len(r["moves"]) <= 2
    for l in L:
        l.last_move_s = 5.0
    r2 = balance(L, now_s=10.0, min_dwell_s=900.0)                              # everything moved 5 s ago: nothing may move again
    assert r2["moves"] == []
    assert balance(L, now_s=2000.0, min_dwell_s=900.0)["unbalance_after_pct"] <= unbalance_pct(phase_currents(L)) + 1e-9


def test_phase_theft_screen_flags_only_the_phase_with_the_gap():
    s = phase_theft_screen([1000, 1000, 1000], [960, 960, 840])
    assert [x["flag"] for x in s] == [False, False, True]


def test_capacitor_bank_reaches_target_never_leads_and_honours_discharge_time():
    b = BankController(); out = [b.update(t, 400, 300) for t in (0, 5, 10, 200)]
    assert out[-1]["pf"] >= 0.97 and not any(o["leading"] for o in out)
    assert kvar_needed(400, 300, 0.97) == pytest.approx(199.8, abs=0.1) and loss_ratio(400, 300, 100) < 0.75
    b2 = BankController(discharge_s=60.0); b2.update(0, 400, 300); b2.update(1, 400, 300); b2.update(2, 400, 300); b2.update(3, 400, 300)
    on = b2.steps_on; b2.update(4, 400, 0.0)                                    # load drops: step off
    assert b2.steps_on < on and b2.last_off_s == 4
    before = b2.steps_on; b2.update(10, 400, 300)                               # 6 s after switching off: may not re-energise
    assert b2.steps_on == before
    assert resonance_order(10000, 500) == pytest.approx(4.47, abs=0.01) and statcom_setpoint(300, 400, 150) == 150 and pf(0, 0) == 1.0
