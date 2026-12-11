"""Regional engineering packs: US_NA, EU_ENTSOE, MENA_GCC (IN_ASIA_AFRICA is covered by the Phase 2 engines + test_phase3/4)."""
import numpy as np
import pytest

from gridos.datacenter import pulse as P
from gridos.l1_twin import freq_aggregate as FA, hvdc_mtdc_dyn as HV, transformer_thermal as TT, dlr
from gridos.l3_packets import market as MK
from gridos.l4_ai import derms_vpp as DV, district_cooling as DC, surplus_sinks as SS, water_energy as WE, wildfire_psps as WF
from gridos.l5_intel import forecast_ext as FE


# ------------------------------------------------------------------ US
def test_gpu_step_absorbed_within_ramp_limit_and_sized_correctly():
    dt = 0.01
    t = np.arange(0, 120, dt)
    load = np.where(t < 10, 20.0, 120.0)                                    # 100 MW GPU step
    need = P.required_storage_for_step(100.0, 5.0)
    assert need["energy_mwh"] == pytest.approx(100.0 ** 2 / (2 * 5.0) / 3600 * 1.2) and need["ramp_time_s"] == 20.0
    st = P.Storage(power_mw=need["power_mw"], energy_mwh=max(need["energy_mwh"] * 3, 1.0), soc0=0.5)
    r = P.absorb_gpu_step(load, st, dt, ramp_limit_mw_s=5.0, tau_s=8.0)
    assert r["load_max_ramp_mw_s"] > 1000 and r["ramp_limit_met"] and r["poi_max_ramp_mw_s"] <= 5.1
    assert r["saturated_steps"] == 0 and r["storage_min_soc"] > 0.0 and r["h_equivalent_s"] > 0.5
    tiny = P.absorb_gpu_step(load, P.Storage(power_mw=10.0, energy_mwh=0.05), dt, 5.0, 8.0)
    assert tiny["saturated_steps"] > 0                                       # an undersized buffer is reported, not hidden


def test_hif_detected_while_switching_loads_and_steps_are_not_flagged():
    fs, f0 = 3840.0, 60.0
    def run(sig):
        d, n, out = WF.HifDetector(fs, f0), int(4 * fs / f0), None
        for k in range(0, len(sig) - n, n):
            out = d.update(sig[k:k + n])
            if out["trip"]:
                return k / fs, out
        return None, out
    t_trip, o = run(WF.synth_feeder_current(fs, f0, 6.0, 300, arc_a=15.0, arc_start_s=2.0, seed=1))
    assert t_trip is not None and 2.0 < t_trip < 3.0 and o["detect_latency_ms"] < 1000 and o["island_action_ms"] < 8.4      # action < half cycle at 60 Hz
    for kw in (dict(smps_frac=0.0), dict(smps_frac=0.25), dict(smps_frac=0.25, step_at_s=2.5, step_frac=0.4), dict(smps_frac=0.1, step_at_s=3.0, step_frac=-0.5)):
        for seed in range(4):
            assert run(WF.synth_feeder_current(fs, f0, 6.0, 300, seed=seed, **kw))[0] is None, (kw, seed)                # no false trips
    hot, _ = run(WF.synth_feeder_current(fs, f0, 6.0, 300, smps_frac=0.25, arc_a=25.0, arc_start_s=2.0, seed=5))
    assert hot is not None                                                                                               # arc on top of a harmonic-rich load


def test_ferc2222_registration_checks():
    mk = lambda n, kw: DV.Asset(n, "bess", kw, kw, e_cap_kwh=2 * kw, soc_kwh=kw)
    a = [mk("a", 60.0), mk("b", 80.0)]
    ok = DV.validate_registration(DV.AggregationRegistration("AGG1", "ISO-X", a, {"a": "N1", "b": "N1"}, {"a": "U1", "b": "U1"}))
    assert ok["ok"] and ok["capacity_kw"] == 140.0
    small = DV.validate_registration(DV.AggregationRegistration("AGG1", "ISO-X", [mk("c", 30.0)], {"c": "N1"}, {"c": "U1"}))
    assert not small["ok"] and "minimum" in small["issues"][0]
    multi = DV.validate_registration(DV.AggregationRegistration("AGG1", "ISO-X", a, {"a": "N1", "b": "N2"}, {"a": "U1", "b": "U1"}))
    assert any("single node" in i for i in multi["issues"]) and DV.validate_registration(DV.AggregationRegistration("AGG1", "ISO-X", a, {"a": "N1", "b": "N2"}, {"a": "U", "b": "U"}, allow_multi_node=True))["ok"]
    first = DV.AggregationRegistration("AGG1", "ISO-X", a, {"a": "N1", "b": "N1"}, {"a": "U1", "b": "U1"})
    dup = DV.validate_registration(DV.AggregationRegistration("AGG2", "ISO-X", a, {"a": "N1", "b": "N1"}, {"a": "U1", "b": "U1"}), [first])
    assert any("double counting" in i for i in dup["issues"])
    bid = DV.wholesale_bid([DV.Asset("x", "bess", 50, 50, 100, 50, cost=30), DV.Asset("y", "bess", 50, 50, 100, 50, cost=10)], 1.0, 0.0)
    assert bid[0][0] == 10.0 and bid[-1][1] >= bid[0][1]


def test_openadr3_event_validation_and_dispatch():
    assets = [DV.Asset("b1", "bess", 100, 100, 400, 300, last_seen_s=0.0)]
    ev = {"programID": "P1", "intervals": [{"id": 0, "payloads": [{"type": "LOAD_DISPATCH", "values": [60.0]}]}]}
    out = DV.openadr3_to_dispatch(ev, assets, 0.25, 0.0)
    assert out["accepted"] and out["requested_kw"] == 60.0 and out["dispatch"] is not None
    for bad in ({}, {"programID": "P", "intervals": []}, {"programID": "P", "intervals": [{"payloads": [{"type": "NOPE", "values": [1]}]}]},
                {"programID": "P", "intervals": [{"payloads": [{"type": "SIMPLE", "values": [float("nan")]}]}]}):
        assert DV.openadr3_to_dispatch(bad, assets, 0.25, 0.0)["accepted"] is False
    assert DV.openadr3_report("P1", "E1", 58.0, "2026-12-10T00:00:00Z")["resources"][0]["intervals"][0]["payloads"][0]["values"] == [58.0]


# ------------------------------------------------------------------ EU
def _low_inertia():
    return FA.AggregateParams(s_mw=6000.0, h_s=2.0, headroom_mw=500.0, droop=0.05, damping_mw_per_hz=150.0)


def test_synthetic_inertia_lowers_rocof_and_responds_within_200ms():
    p = _low_inertia()
    t, f0 = FA.simulate(p, 1200.0, 20.0, 0.02)
    t2, f1, psi = FA.simulate_with_synthetic_inertia(p, 1200.0, si_mva=800.0, h_syn_s=6.0, si_max_mw=500.0, delay_s=0.08, tau_si_s=0.03, t_end=20.0)
    m0, m1 = FA.metrics(t, f0), FA.metrics(t2, f1)
    assert abs(m1["rocof_hz_s"]) < 0.8 * abs(m0["rocof_hz_s"]) and m1["nadir_hz"] > m0["nadir_hz"] and psi.max() > 100.0
    assert FA.synthetic_inertia_response_time_s(0.08, 0.03) < 0.2 and FA.synthetic_inertia_response_time_s(0.15, 0.05) > 0.2
    first = int(np.argmax(psi > 1.0))
    assert t2[first] < 0.2                                                  # starts delivering power inside 200 ms of the event


def test_rocof_relay_trips_on_low_inertia_loss_not_on_stiff_grid():
    low, stiff = _low_inertia(), FA.AggregateParams(s_mw=6000.0, h_s=6.0, headroom_mw=500.0)
    t, f = FA.simulate(low, 2400.0, 5.0, 0.02)
    assert FA.RocofRelay(limit_hz_s=1.0, window_s=0.5).scan(t, f)["trip"]
    t, f = FA.simulate(stiff, 600.0, 5.0, 0.02)
    assert not FA.RocofRelay(limit_hz_s=1.0, window_s=0.5).scan(t, f)["trip"]
    t, f = FA.simulate(low, 2400.0, 5.0, 0.02)
    assert not FA.RocofRelay(limit_hz_s=50.0, window_s=0.5).scan(t, f)["trip"]


def test_hvdc_inertia_emulation_is_headroom_and_energy_bounded():
    r = HV.hvdc_inertia_emulation(-1.0, 50.0, 2000.0, 4.0, 400.0)
    assert r["dp_mw"] == pytest.approx(2 * 4 * 2000 / 50) or r["saturated"]
    assert HV.hvdc_inertia_emulation(-0.2, 50.0, 2000.0, 4.0, 400.0)["dp_mw"] == pytest.approx(64.0)
    assert HV.hvdc_inertia_emulation(-5.0, 50.0, 2000.0, 4.0, 400.0)["saturated"]
    assert not HV.hvdc_inertia_emulation(-0.2, 50.0, 2000.0, 4.0, 400.0, c_dc_f=1e-4)["cap_only_ok"]      # a small DC cap cannot carry it alone


def test_negative_price_dispatch_and_redispatch():
    price = [50, 40, -10, -30, -5, 60]
    assets = [SS.FlexLoad("electrolyser", 10, 30, 35.0), SS.FlexLoad("heat_pump", 5, 12, 20.0), SS.FlexLoad("ev_fleet", 8, 16, 10.0)]
    r = SS.negative_price_dispatch(price, assets)
    for a in assets:
        assert r["energy_mwh"][a.name] <= a.e_day_max_mwh + 1e-9
        assert np.all(r["plan_mw"][a.name] >= 0) and np.all(r["plan_mw"][a.name] <= a.p_max_mw + 1e-9)
    assert r["plan_mw"]["electrolyser"][3] == 10 and r["negative_hours_used"] == 3 and r["market_income"] > 0         # paid to consume
    assert r["plan_mw"]["ev_fleet"][0] == 0 and r["plan_mw"]["electrolyser"][0] == 0                                    # never at +50
    rd = MK.redispatch_absorb([50, 50, 50], [0, 6, 0], assets, 1.0, 40.0)
    tot = np.sum(list(rd["plan_mw"].values()), axis=0)
    assert tot[1] <= 6.0 + 1e-9 and tot[1] > 0 and tot[0] == 0 and rd["market_income"] + rd["asset_value"] > 0


# ------------------------------------------------------------------ MENA
def test_extreme_heat_derating_55c():
    tb = TT.derating_table()
    assert tb[55] < tb[40] < tb[30] and 0.80 < tb[55] < 0.92 and TT.max_load_at_ambient(55.0, solar_uplift_k=5.0) < tb[55]
    d = dlr.extreme_heat_ampacity(dlr.Conductor(), 55.0, 1100.0)
    assert 5 < d["derate_pct"] < 40


def test_dust_front_nowcast_exposed_in_forecast_ext():
    g = np.clip(1000 * np.sin(np.pi * (np.arange(96) / 4 - 6) / 12), 0, None)
    r = FE.dust_front_ramp(g, 15, 30.0, 10.0, 2.0, now_idx=36)
    assert r["min_multiplier"] < 0.6 and 40 < r["arrival_min"] < 60


def test_ro_load_shifts_into_solar_hours():
    h = np.arange(24)
    solar = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None) * 50
    pl = WE.Plant(q_min_frac=0.4, ramp_frac=0.5)
    r = WE.ro_solar_shift(pl, np.full(24, 12000.0), solar, 50 + 30 * (h > 17) * (h < 22))
    assert r["feasible"] and r["solar_hours_share"] > r["flat_solar_hours_share"] + 0.05 and r["water_served_m3"] == pytest.approx(288000.0)


def test_district_precooling_cuts_peak_transformer_demand():
    h = np.arange(24)
    amb = 38 + 14 * np.exp(-((h - 15) / 4.0) ** 2)                            # up to 52 C at 15:00
    dem = 60 + 40 * np.exp(-((h - 15) / 4.0) ** 2)                            # MW thermal
    r = DC.schedule(DC.District(chiller_mw_e=40.0), dem, amb)
    assert r["feasible"] and r["peak_mw"] < r["no_storage_peak_mw"] and r["peak_reduction_pct"] > 5
    assert r["electric_mw"][15] <= r["peak_mw"] + 1e-6 and r["tes_soc_mwh"][-1] >= 0.2 * 300 - 1e-6
    assert DC.cop(DC.District(), 55.0) < DC.cop(DC.District(), 35.0)
    assert not DC.schedule(DC.District(chiller_mw_e=5.0), dem, amb)["feasible"]                             # undersized plant is reported infeasible
