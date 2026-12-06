import math

import numpy as np
import pytest

from gridos.l1_twin.der_gateway import V2GController, freq_watt, ieee519_ok, limit_apparent, thd_percent, volt_var
from gridos.l1_twin.generation_profiles import GENERATION
from gridos.l2_mesh.crypto import Identity
from gridos.l4_ai.ev_shaping import EV, allocate, check_token, run, sign_token
from gridos.l4_ai.surplus_sinks import TRANSITIONS, HydroUnit, Sink, SurplusAllocator, plan_around_baseload, plan_pumping
from gridos.l5_intel.expansion import plan
from gridos.l5_intel.preemptive_dispatch import Plant, curtailment_floor, run_day, sunny_day
from gridos.profiles import capabilities


def test_generation_table_covers_the_seven_stages_and_flags_nuclear_and_fusion():
    assert {"coal", "gas_ccgt", "hydro", "nuclear", "solar_pv", "wind", "biomass"} <= set(GENERATION)
    assert GENERATION["nuclear"].controllable == "observe" and GENERATION["fusion"].controllable == "n/a"
    assert GENERATION["solar_pv"].inertia_h_s == 0 and GENERATION["coal"].min_stable_frac > GENERATION["hydro"].min_stable_frac


# ---------------------------------------------------------------- pre-emptive dispatch
def test_curtailment_is_set_by_the_thermal_minimum_not_by_foresight():
    pl = Plant(thermal_mw=700, thermal_min_frac=0.35, thermal_ramp_pct_min=0.8, flex_mw=80, flex_mwh=150)
    d, s = sunny_day(peak_mw=450, demand_base=640, demand_swing=130)
    a = run_day(pl, d, s, s, 1); b = run_day(pl, d, s, s, 24)
    assert abs(a["curtailed_mwh"] - b["curtailed_mwh"]) < 5                       # same curtailment with or without foresight
    assert b["curtailed_mwh"] <= curtailment_floor(pl, d, s) + 1e-6
    assert b["unserved_mwh"] < a["unserved_mwh"]                                  # foresight removes part of the evening-ramp shortfall
    hi = run_day(Plant(thermal_mw=700, thermal_min_frac=0.45, thermal_ramp_pct_min=0.8, flex_mw=80, flex_mwh=150), d, s, s, 1)
    assert hi["curtailed_mwh"] > a["curtailed_mwh"] + 300                         # a higher minimum load wastes more


def test_dispatch_balance_and_ramp_limits_hold():
    pl = Plant(); d, s = sunny_day()
    r = run_day(pl, d, s, s, 12)
    u = r["thermal_trace"]; step = pl.thermal_mw * pl.thermal_ramp_pct_min / 100 * 5
    assert np.max(np.abs(np.diff(u))) <= step + 1e-6 and u.min() >= pl.thermal_mw * pl.thermal_min_frac - 1e-6


# ---------------------------------------------------------------- hydro and sinks
def test_pumped_storage_mode_change_takes_minutes():
    u = HydroUnit("p", 150, "fixed"); ready = u.command("PUMP", 0.0)
    assert ready == TRANSITIONS["fixed"][("GEN", "PUMP")] >= 300
    assert u.power_mw(ready - 1) == 0.0 and u.power_mw(ready) == -150.0
    v = HydroUnit("v", 150, "variable"); assert v.command("PUMP", 0.0) < ready
    with pytest.raises(ValueError):
        HydroUnit("x", mode="STOP", target="STOP").command("STOP", 0) or HydroUnit("y", target="GEN").command("SPIN", 0)


def test_pump_plan_starts_early_and_skips_windows_too_short_to_pay():
    u = HydroUnit("p", 150, "fixed")
    plan_ = plan_pumping([0] * 20 + [160] * 30 + [0] * 20, 300, u)
    assert plan_[0][1] == "PUMP" and plan_[0][0] <= 20 * 300 - TRANSITIONS["fixed"][("GEN", "PUMP")] and plan_[1][1] == "GEN"
    assert plan_pumping([0] * 5 + [160] * 1 + [0] * 5, 300, u) == []


def test_allocator_respects_ramp_and_headroom_and_dump_is_last_resort():
    sinks = [Sink("psp", 150, 30, 0.75, 10.0, 0), Sink("dump", 400, 1e9, 1.0, 1e9, 9)]
    al = SurplusAllocator(sinks)
    r1 = al.step(200, 60); assert r1["absorbed"]["psp"] == 30 and r1["absorbed"]["dump"] == 170 and r1["curtailed_mw"] == 0
    r2 = al.step(200, 60); assert r2["absorbed"]["psp"] == 60
    assert al.step(1000, 60)["curtailed_mw"] > 0                                 # more than every sink can take: reported, not hidden
    e = SurplusAllocator([Sink("tiny", 100, 1e9, 1.0, 0.5, 0)]); e.step(100, 3600)
    assert e.step(100, 3600)["absorbed"]["tiny"] == 0.0                           # energy headroom exhausted


def test_baseload_plan_never_commands_the_reactor():
    sinks = [Sink("psp", 150, 30, 0.75, 400.0, 0), Sink("dump", 400, 1e9, 1.0, 1e9, 9)]
    r = plan_around_baseload(1000.0, [900.0] * 30 + [520.0] * 30, sinks, 60.0, trip_at=30, export_lost_mw=300.0)
    assert r["command_to_reactor"] is None and r["worst_unabsorbed_mw"] > 0


# ---------------------------------------------------------------- EV
def _fleet(n=30):
    return [EV(f"ev{i}", 25.0, 18 + 0.1 * i, 30.0, 7.4) for i in range(n)]


def test_coordination_holds_the_transformer_limit_and_still_charges_everyone():
    base = [55 + 30 * math.sin(math.pi * (i * 0.25) / 12) for i in range(48)]
    unc = run(_fleet(), base, 150.0, coordinated=False, t0_h=18); co = run(_fleet(), base, 150.0, coordinated=True, t0_h=18)
    assert unc["peak_kw"] > 250 and unc["over_limit_periods"] > 0
    assert co["peak_kw"] <= 150.0 + 1e-6 and co["over_limit_periods"] == 0 and co["unmet_kwh"] < 1e-6 and co["jain_fairness"] > 0.99


def test_an_impossible_limit_is_reported_as_unmet_energy():
    base = [55 + 30 * math.sin(math.pi * (i * 0.25) / 12) for i in range(48)]
    r = run(_fleet(), base, 100.0, coordinated=True, t0_h=18)
    assert r["peak_kw"] <= 100.0 + 1e-6 and r["unmet_kwh"] > 100


def test_minimum_charge_power_and_urgency_order():
    evs = [EV("urgent", 20.0, 0.0, 3.0, 7.4), EV("relaxed", 20.0, 0.0, 30.0, 7.4)]
    g = allocate(evs, 0.0, 8.0)
    assert g["urgent"] > g["relaxed"] and sum(g.values()) <= 8.0 + 1e-9
    g2 = allocate(evs, 0.0, 1.0)                                                  # below one charger's minimum: nobody can run
    assert all(v == 0.0 for v in g2.values())
    assert allocate(evs, 0.0, 0.0) == {"urgent": 0.0, "relaxed": 0.0}


def test_charge_tokens_verify_expire_and_resist_tampering():
    ident = Identity("shaper"); tok = sign_token(ident, "ev0", 3.2, 20.0, 0.25)
    assert check_token(ident.public, tok, 20.1) == 3.2 and check_token(ident.public, tok, 20.5) == 0.0 and check_token(ident.public, tok, 19.9) == 0.0
    assert check_token(ident.public, {**tok, "kw": 7.4}, 20.1) == 0.0 and check_token(Identity("x").public, tok, 20.1) == 0.0 and check_token(ident.public, {}, 20.1) == 0.0


# ---------------------------------------------------------------- DER / V2G
def test_volt_var_and_freq_watt_curves():
    assert volt_var(0.90) == 0.44 and volt_var(1.0) == 0.0 and volt_var(1.10) == -0.44 and volt_var(0.95) == pytest.approx(0.22)
    assert freq_watt(50.0) == 1.0 and freq_watt(50.03) == pytest.approx(1.0, abs=1e-9) and 0.6 < freq_watt(51.0) < 0.62
    p, q = limit_apparent(90.0, 60.0, 100.0)
    assert math.hypot(p, q) == pytest.approx(100.0) and p == 90.0


def test_v2g_protects_the_departure_requirement():
    a = V2GController(soc=0.9, depart_h=8.0, need_soc_at_depart=0.8)
    assert a.command(7.4, 1.0, 1.0) > 0
    b = V2GController(soc=0.5, depart_h=2.0, need_soc_at_depart=0.8)
    assert b.command(7.4, 1.0, 1.0) == 0.0                                        # needs charging first
    c = V2GController(soc=0.31, reserve_soc=0.30)
    g = c.command(7.4, 0.0, 1.0)
    assert c.soc >= 0.30 - 1e-9 and g < 7.4
    d = V2GController(soc=0.5)
    assert d.command(-7.4, 0.0, 1.0) == -7.4 and d.soc > 0.5


def test_thd_and_ieee519():
    fs = 10000.0; t = np.arange(int(fs * 0.2)) / fs
    clean = np.sin(2 * np.pi * 50 * t); dirty = clean + 0.06 * np.sin(2 * np.pi * 250 * t) + 0.04 * np.sin(2 * np.pi * 350 * t)
    assert thd_percent(clean, fs) < 1e-6 and thd_percent(dirty, fs) == pytest.approx(math.hypot(6, 4), rel=1e-3)
    assert ieee519_ok(4.0, 0.4) and not ieee519_ok(9.0, 0.4) and not ieee519_ok(6.0, 11.0) and ieee519_ok(4.0, 11.0) and ieee519_ok(4.0, 0.4, {5: 4.0}) and not ieee519_ok(4.0, 0.4, {5: 6.0})


# ---------------------------------------------------------------- thermal routing, expansion, profiles
def _twin():
    from gridos.common.types import GenKind, Priority
    from gridos.l1_twin.area import Area
    from gridos.l1_twin.components import Generator, LoadBlock
    from gridos.l1_twin.grid import GridTwin, Tie
    tw = GridTwin()
    for n, g, ld in (("A", 1000, 100), ("B", 100, 600), ("C", 100, 100)):
        a = Area(n); a.generators = [Generator(f"{n}-g", GenKind.THERMAL, g, inertia_h=4.0)]; a.loads = [LoadBlock(f"{n}-l", ld, Priority.NORMAL)]; tw.add_area(a)
    tw.add_tie(Tie("A", "B", 500, "AC", 100)); tw.add_tie(Tie("A", "C", 500, "AC", 100)); tw.add_tie(Tie("C", "B", 500, "AC", 100))
    return tw


def test_hot_weather_lowers_the_cap_and_the_router_moves_traffic_to_the_alternate_path():
    from gridos.common.types import EnergyPacket
    from gridos.l1_twin.dlr import Conductor
    from gridos.l3_packets.router import EnergyRouter
    from gridos.l3_packets.thermal_routing import LineSpec, thermal_caps, thermal_mw
    drake = Conductor(); specs = [LineSpec("A", "B", drake, 220.0, 1), LineSpec("A", "C", drake, 220.0, 2), LineSpec("C", "B", drake, 220.0, 2)]
    assert thermal_mw(specs[0], 15, 2.0, 0) > thermal_mw(specs[0], 48, 0.3, 1000) > 200
    cool = EnergyRouter(_twin()); thermal_caps(cool, specs, (15.0, 2.0, 0.0))
    hot = EnergyRouter(_twin()); caps = thermal_caps(hot, specs, (48.0, 0.3, 1000.0))
    pk = EnergyPacket("A", "B", 450.0, 900.0)
    rc = cool.route([pk], {"A": 900.0}, None); rh = hot.route([pk], {"A": 900.0}, None)
    assert caps[("A", "B")][2] < 500 and rh.edge_flow_mw[("A", "B")] <= caps[("A", "B")][2] + 1e-6
    assert rh.edge_flow_mw.get(("A", "C"), 0.0) > 100 and rc.edge_flow_mw.get(("A", "C"), 0.0) < 1.0
    assert rh.delivered_mw == pytest.approx(rc.delivered_mw, rel=0.02)


def test_expansion_plan_grows_with_demand_and_never_leaves_load_unserved():
    rows = [plan(growth=g) for g in (0.0, 0.3, 0.6)]
    for a, b in zip(rows, rows[1:]):
        assert b["solar_mw"] > a["solar_mw"] and b["line_mw"] > a["line_mw"] and b["annual_cost"] > a["annual_cost"]
    assert all(r["unserved_mwh_y"] < 1.0 for r in rows)
    dear_line = plan(growth=0.3, c=__import__("gridos.l5_intel.expansion", fromlist=["Costs"]).Costs(line_per_mw_y=200_000.0))
    assert dear_line["line_mw"] < rows[1]["line_mw"]                              # a dearer line is built smaller


def test_deployment_profiles_name_what_each_missing_device_blocks():
    c = capabilities({"feeder_meter", "dt_meter", "smart_meter"})
    assert "feeder_energy_balance" in c["enabled"] and "phase_switching" in c["blocked_by_missing_hardware"]
    c2 = capabilities({"feeder_meter", "dt_meter", "smart_meter", "phase_selector", "microcontroller"})
    assert "phase_switching" in c2["enabled"] and "phase_switching" not in c2["blocked_by_missing_hardware"]
