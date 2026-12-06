"""Multi-currency/ToU billing, prepaid metering, Monte Carlo at 1000 shocks, and the removal of the railway/metro sector."""
import datetime as dt
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from gridos.l2_mesh.hsm import SoftHsm
from gridos.l2_mesh.zerotrust import CommandGate, Role, TrustRegistry, sign_command
from gridos.l3_packets.clearing import FxTable
from gridos.l5_intel.prepaid import PrepaidConfig, PrepaidError, PrepaidMeter, PState, make_token
from gridos.l5_intel.tariffs import ILLUSTRATIVE_PLANS, Band, TariffError, TariffPlan, Tax, bill, convert, marginal_price, rate_at, validate_plan

ROOT = Path(__file__).resolve().parents[1]
D = Decimal


# ---------------------------------------------------------------- tariffs
def test_every_preset_plan_is_valid_and_flagged_unverified():
    for k, p in ILLUSTRATIVE_PLANS.items():
        assert validate_plan(p) == [] and p.verified is False and "ILLUSTRATIVE" in p.note, k


def test_all_five_requested_currencies_are_billed_and_invoices_add_up_exactly():
    start = dt.datetime(2026, 7, 1); kwh = [0.5] * 24 * 30
    for k in ("USA", "EU", "UAE", "KSA", "INDIA"):
        inv = bill(ILLUSTRATIVE_PLANS[k], kwh, None, start)
        assert inv["total"] == sum((v for _, v in inv["lines"]), D(0)) and inv["total"] > 0
        assert inv["currency"] == {"USA": "USD", "EU": "EUR", "UAE": "AED", "KSA": "SAR", "INDIA": "INR"}[k]
        assert inv["total"] == inv["total"].quantize(D("0.01"))


def test_time_of_use_picks_the_right_band_weekday_weekend_and_season():
    uae = ILLUSTRATIVE_PLANS["UAE"]
    assert rate_at(uae, dt.datetime(2026, 7, 6, 13)) == D("0.38")           # July Monday 13:00: summer peak
    assert rate_at(uae, dt.datetime(2026, 7, 6, 3)) == D("0.30")
    assert rate_at(uae, dt.datetime(2026, 7, 11, 13)) == D("0.30")          # Saturday: no peak
    assert rate_at(uae, dt.datetime(2026, 1, 7, 13)) == D("0.30")           # January: no summer peak


def test_tax_stack_demand_charge_export_credit_and_minimum_bill():
    p = TariffPlan("t", "EUR", (Band("all", tuple(range(24)), D("0.10")),), fixed_monthly=D("5"), demand_per_kw=D("2"), export_credit=D("0.04"),
                   taxes=(Tax("energy tax", D("10"), "energy"), Tax("VAT", D("20"), "all")), min_bill=D("0"))
    inv = bill(p, [1.0] * 10, [0.5] * 10, dt.datetime(2026, 3, 2), peak_kw=3)
    d = dict((n.split(" (")[0].split(" ")[0] + (" " + n.split(" ")[1] if n.startswith("energy") else ""), v) for n, v in inv["lines"])
    energy = D("1.00") - D("0.20")                                          # 10 kWh * 0.10 - 5 kWh * 0.04
    assert energy == D("0.80")
    names = [n for n, _ in inv["lines"]]
    amount = {n: v for n, v in inv["lines"]}
    assert amount[[n for n in names if n.startswith("energy tax")][0]] == D("0.08")             # 10 % of net energy
    assert amount[[n for n in names if n.startswith("VAT")][0]] == (D("0.80") + D("5.00") + D("6.00")) * D("0.20")
    big_min = TariffPlan("m", "USD", (Band("all", tuple(range(24)), D("0.1")),), min_bill=D("10"))
    assert bill(big_min, [1.0], None, dt.datetime(2026, 1, 1))["total"] == D("10")


def test_plan_with_a_gap_or_overlap_is_refused():
    gap = TariffPlan("g", "USD", (Band("day", tuple(range(6, 22)), D("0.1")),))
    assert any("0 bands" in e for e in validate_plan(gap))
    over = TariffPlan("o", "USD", (Band("a", tuple(range(24)), D("0.1")), Band("b", (5,), D("0.2"))))
    assert any("2 bands" in e for e in validate_plan(over))
    with pytest.raises(TariffError):
        bill(gap, [1.0], None, dt.datetime(2026, 1, 1))


def test_bad_inputs_and_fx_without_a_rate_are_refused():
    p = ILLUSTRATIVE_PLANS["USA"]
    for bad in (-1.0, float("nan")):
        with pytest.raises(TariffError):
            bill(p, [bad], None, dt.datetime(2026, 1, 1))
    with pytest.raises(TariffError, match="no FX rate"):
        convert(D(1), "EUR", "INR", FxTable())
    fx = FxTable()
    assert convert(D("10"), "USD", "AED", fx) == D("36.72") and convert(D("3.75"), "SAR", "USD", fx) == D("1.00")        # published pegs only; 36.725 rounds half-even to 36.72


def test_marginal_price_includes_energy_taxes():
    p = ILLUSTRATIVE_PLANS["INDIA"]
    assert marginal_price(p, dt.datetime(2026, 3, 3, 20)) == D("9.5") * D("1.05")


# ---------------------------------------------------------------- prepaid
KEY = b"k"; T0 = dt.datetime(2026, 3, 2, 10)


def _meter(**cfg):
    return PrepaidMeter("M1", ILLUSTRATIVE_PLANS["INDIA"], KEY, PrepaidConfig(**cfg))


def test_money_is_conserved_exactly_over_a_long_run():
    m = _meter(); rng = np.random.default_rng(1); seq = 0
    for i in range(24 * 90):
        ts = T0 + dt.timedelta(hours=i)
        m.consume(ts, 0.0 if m.relay_open else float(rng.uniform(0.1, 1.5)))
        if i % 200 == 0:
            seq += 1; m.redeem(ts, make_token(KEY, "M1", D("300"), seq, "INR"))
    assert m.ledger_balance_ok and len(m.ledger) > 300 and any(k == "topup" for _, k, _, _ in m.ledger)


def test_warnings_then_emergency_credit_then_disconnect_and_reconnect_on_topup():
    m = _meter(friendly_hours=())
    m.redeem(T0, make_token(KEY, "M1", D("60"), 1, "INR"))
    ts = T0; seen = []
    while m.state != PState.DISCONNECTED and ts < T0 + dt.timedelta(days=5):
        ts += dt.timedelta(hours=1); m.consume(ts, 1.0); seen.append(m.state)
    assert PState.LOW_CREDIT in seen and PState.EMERGENCY in seen and m.relay_open
    assert m.balance <= -m.cfg.emergency_credit                                  # only after the emergency credit is used up
    m.redeem(ts, make_token(KEY, "M1", D("500"), 2, "INR"))
    assert not m.relay_open and m.state == PState.ACTIVE


def test_protected_accounts_are_never_disconnected_the_debt_is_recorded():
    m = _meter(protected=True, friendly_hours=())
    for i in range(24 * 10):
        m.consume(T0 + dt.timedelta(hours=i), 5.0)
    assert not m.relay_open and m.balance < -100 and any(e[1] == "PROTECTED_NO_DISCONNECT" for e in m.events)


def test_disconnect_is_deferred_in_friendly_hours_and_during_a_hold_then_fires():
    m = _meter(); m.balance = D("-30")                                           # past the emergency credit already
    night = dt.datetime(2026, 3, 2, 23)
    m.consume(night, 0.1)
    assert not m.relay_open and any(e[1] == "DISCONNECT_DEFERRED" for e in m.events)
    m.tick(dt.datetime(2026, 3, 3, 9)); assert m.relay_open                     # morning: window over, deferred disconnect fires
    h = _meter(); h.balance = D("-30"); h.hold_disconnect = True               # heat-wave hold declared by the operator
    h.consume(dt.datetime(2026, 7, 2, 14), 0.1); assert not h.relay_open
    h.hold_disconnect = False; h.tick(dt.datetime(2026, 7, 2, 15)); assert h.relay_open


def test_tokens_replay_forgery_wrong_meter_and_limit_are_refused():
    m = _meter(); t1 = make_token(KEY, "M1", D("100"), 1, "INR"); m.redeem(T0, t1)
    for bad in (t1, t1[:-1] + ("0" if t1[-1] != "0" else "1"), make_token(KEY, "OTHER", D("100"), 2, "INR"), make_token(b"wrong", "M1", D("100"), 3, "INR"), "garbage", make_token(KEY, "M1", D("9000"), 4, "INR")):
        with pytest.raises(PrepaidError):
            m.redeem(T0, bad)
    assert m.balance == D("100") and sum(1 for e in m.events if e[1] == "TOKEN_REFUSED") >= 5


def test_energy_with_the_relay_open_raises_a_bypass_alarm():
    m = _meter(friendly_hours=()); m.balance = D("-100"); m.consume(T0, 0.5); assert m.relay_open
    m.consume(T0 + dt.timedelta(hours=1), 0.5)
    assert any(e[1] == "BYPASS_SUSPECTED" for e in m.events)


def test_meter_works_offline_and_uplink_is_events_only():
    m = _meter(); rng = np.random.default_rng(0)
    for i in range(24 * 30):
        m.consume(T0 + dt.timedelta(hours=i), 0.0 if m.relay_open else float(rng.uniform(0.1, 0.9)))           # no gate, no link anywhere
    assert m.uplink_bytes() < 30 * 24 * 40 / 5


def _gate():
    h = SoftHsm("p"); h.login("p"); pub = h.generate("op")
    reg = TrustRegistry(); reg.enrol("op", pub, Role("amr", frozenset({"METER_DISCONNECT", "METER_RECONNECT"}), ("meter",), 1.0, rate_per_min=100))
    return h, CommandGate(reg, clock=lambda: 1000.0)


def test_remote_orders_need_the_gate_and_respect_protection_and_friendly_hours():
    h, g = _gate()
    cmd = lambda seq, kind: sign_command(h, "op", "op", seq, {"kind": kind, "target": "meter-M1", "value": 1.0, "reason": ""}, ts=1000.0)
    m = _meter()
    day = dt.datetime(2026, 3, 2, 11)
    assert m.apply_command(day, cmd(1, "METER_DISCONNECT"), g)["done"] and m.relay_open
    forged = cmd(2, "METER_RECONNECT"); forged["cmd"]["target"] = "meter-OTHER"
    assert not m.apply_command(day, forged, g)["done"]
    assert m.apply_command(day, cmd(3, "METER_RECONNECT"), g)["done"] and not m.relay_open
    assert not m.apply_command(dt.datetime(2026, 3, 2, 22), cmd(4, "METER_DISCONNECT"), g)["done"]          # friendly hours
    p = _meter(protected=True); assert not p.apply_command(day, cmd(5, "METER_DISCONNECT"), g)["done"] and not p.relay_open


# ---------------------------------------------------------------- scenarios, Monte Carlo, region
def test_round13_scenarios_run_and_state_their_scope():
    from gridos.sim.cli import _summary
    t = _summary("multi-tariff"); assert all(v["adds_up"] for v in t["same_consumption_month"].values()) and "ILLUSTRATIVE" in t["note"]
    p = _summary("prepaid-meter"); assert all(v["ledger_balance_ok"] for k, v in p.items() if k in ("household", "hospital_protected")) and set(p["token_attacks"].values()) == {"refused"}
    assert "DISCONNECTED" not in p["hospital_protected"]["events"] and p["household"]["events"].get("BYPASS_SUSPECTED", 0) == 0


def test_monte_carlo_one_thousand_shocks_never_crashes_or_returns_nan():
    from gridos.sim.cli import _summary
    r = _summary("mc-1000")
    assert r["shocks_per_case"] == 1000 and r["crashed_or_non_finite_cases"] == 0
    assert r["cases"]["low_inertia_stress_with_storage"]["p_below_ufls"] < r["cases"]["low_inertia_stress_no_storage"]["p_below_ufls"]


def test_region_presets_carry_a_consistent_currency_and_plan():
    from gridos.regionconf import PRESETS
    assert {p.currency for p in PRESETS.values()} >= {"USD", "EUR", "INR", "AED", "SAR"}
    assert all(ILLUSTRATIVE_PLANS[p.tariff].currency == p.currency for p in PRESETS.values())


# ---------------------------------------------------------------- railway / metro removed
def test_no_railway_or_metro_code_scenario_or_doc_is_left():
    import re
    assert not (ROOT / "src" / "gridos" / "rail").exists() and not (ROOT / "tests" / "test_rail_regen.py").exists()
    from gridos.sim import cli
    names = cli.SCENARIOS + cli.V07 + cli.V08 + cli.V09 + cli.V10 + cli.V11 + cli.V12 + cli.V13 + cli.V14
    assert not [n for n in names if n.startswith(("rail", "metro"))]
    from gridos.regionconf import FEATURES
    assert not [f for f in FEATURES if f.startswith("rail")]
    pat = re.compile(r"\brailway|\bmetro-regen|\brail-regen|\bneutral section|\brail\.regen|gridos\.rail", re.I)
    hits = [str(p.relative_to(ROOT)) for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "docs").glob("*.md")) + [ROOT / "README.md", ROOT / "README_DEMO.md"] if p.name != "NOTES_COVERAGE.md" and pat.search(p.read_text(encoding="utf-8", errors="ignore"))]            # the coverage note names what was removed
    assert not hits, hits


def test_prepaid_rejects_nan_and_negative_energy():
    m = _meter()
    for bad in (float("nan"), -1.0, float("inf")):
        with pytest.raises(PrepaidError):
            m.consume(T0, bad)
    assert m.balance == 0
