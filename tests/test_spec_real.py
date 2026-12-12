"""Round-5 hardening of the design-note items: real sockets, modal prediction, sourced data, physical solar, additive forecasting."""
import datetime as dt
import os
import socket
import tempfile
import time

import numpy as np

from gridos.l1_twin.modbus_tcp import ModbusError, ModbusTcpBackend, ModbusTcpServer
from gridos.l1_twin.pmu import (CMD_ON, PmuConfig, PmuError, PmuTcpClient, PmuTcpServer, decode_command, encode_command)
from gridos.l1_twin.pmu import MemoryRegisterBank, SmartInverterDriver
from gridos.l1_twin.state_vector import PhaseTracker, modal_predict
from gridos.l1_twin.sunspec import M123, SunSpecInverter, build_image, discover
from gridos.l3_packets.clearing import ClearingNode, FxTable, settlement_instructions_csv
from gridos.l4_ai.kinetic import measure_goose_loopback
from gridos.l5_intel.forecast_ext import (AdditiveForecaster, FestivalCalendar, clear_sky_ghi, demo_events, load_with_events, mape,
                                          solar_position, synthetic_weather)
from gridos.l5_intel.macro_alloc import plan_macro, south_asia_system
from gridos.l5_intel.policy_sim import solar_shape
from gridos.l5_intel.regions import REGIONS

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "snapshots")
DT = 0.1
T = np.arange(0, 900, DT)


# ----------------------------------------------------------------------------- 30 s predictor: oscillation and steps
def _run(clean, noise, start, seed=1):
    rng = np.random.default_rng(seed)
    sig = clean + rng.normal(0, noise, len(T))
    pt = PhaseTracker(["a"], r={"a": noise ** 2})
    P, O, H = [], [], []
    for i in range(len(T)):
        pt.update(T[i], {"a": sig[i]})
        if i >= start and i + 300 < len(T) and i % 25 == 0:
            P.append(pt.predict(30.0)["a"]); O.append(clean[i + 300]); H.append(sig[i])
    rms = lambda a, b: float(np.sqrt(np.mean((np.array(a) - np.array(b)) ** 2)))
    return rms(P, O), rms(H, O), pt


def test_modal_fit_predicts_damped_oscillation_with_trend_far_better_than_hold():
    for damp, f in ((0.003, 0.25), (0.001, 0.13)):
        clean = 10 + 3 * np.exp(-damp * T) * np.sin(2 * np.pi * f * T) + 0.002 * T
        mine, hold, pt = _run(clean, 0.3, 700)
        assert mine < 0.45 and mine < 0.5 * hold                      # about 5x lower 30 s error than "no change"
    assert pt.last_mode["a"].startswith("modal")


def test_modal_predict_recovers_known_modes():
    t = np.arange(0, 60, 0.1)
    y = 5 + 0.01 * t + 2.0 * np.exp(-0.01 * t) * np.cos(2 * np.pi * 0.2 * t + 0.4) + 0.7 * np.cos(2 * np.pi * 0.55 * t)
    p, rms, m = modal_predict(t, y + np.random.default_rng(0).normal(0, 0.05, len(t)), 30.0, 0.05)
    truth = 5 + 0.01 * 90 + 2.0 * np.exp(-0.01 * 90) * np.cos(2 * np.pi * 0.2 * 90 + 0.4) + 0.7 * np.cos(2 * np.pi * 0.55 * 90)
    assert abs(p - truth) < 0.4 and m >= 4 and rms < 0.1               # two real modes = two conjugate pairs
    assert modal_predict(t, np.random.default_rng(1).normal(0, 0.3, len(t)), 30.0, 0.3) is None      # pure noise: no mode


def test_step_is_unpredictable_but_the_filter_reconverges_within_seconds():
    step = 10 + np.where(T > 400, 5, 0.0)
    after_err, hold_err, pt = _run(step, 0.3, 4150)                     # predictions made 15 s after the step
    assert pt.k["a"].resets == 1 and after_err < 0.12 and after_err < hold_err
    all_err, _, _ = _run(step, 0.3, 100)
    assert all_err > 0.5                                                # across the step itself there is no skill: not hidden


def test_oscillation_does_not_trigger_the_step_detector():
    clean = 10 + 3 * np.sin(2 * np.pi * 0.25 * T)
    _, _, pt = _run(clean, 0.3, 700)
    assert pt.k["a"].resets == 0


def test_short_history_predicts_the_last_level_not_a_noisy_slope():
    pt = PhaseTracker(["a"], r={"a": 0.09})
    for i in range(20):
        pt.update(i * 0.1, {"a": 10 + np.random.default_rng(i).normal(0, 0.3)})
    assert abs(pt.predict(30.0)["a"] - 10) < 1.5 and pt.last_mode["a"] == "hold"


# ----------------------------------------------------------------------------- real Modbus/TCP + SunSpec
def test_modbus_tcp_functions_and_exceptions_over_a_real_socket():
    regs = {i: i for i in range(100)}
    srv = ModbusTcpServer(regs, n_regs=200).start()
    try:
        be = ModbusTcpBackend(srv.host, srv.port, operation_mode="CLOSED_LOOP")
        assert be.c.read_holding(10, 5) == [10, 11, 12, 13, 14]
        be.c.write_single(50, 1234); assert regs[50] == 1234
        be.c.write_multiple(60, [1, 2, 3]); assert [regs[60], regs[61], regs[62]] == [1, 2, 3]
        for call in (lambda: be.c.read_holding(190, 20), lambda: be.c.read_holding(0, 0), lambda: be.c._txn(bytes([0x2B, 0, 0]))):
            try:
                call(); assert False
            except ModbusError:
                pass
        assert be.read_block(0, 200)[:3] == [0, 1, 2] and len(be.read_block(0, 200)) == 200
    finally:
        srv.close()


def test_sunspec_discovery_and_inverter_control_through_tcp():
    img = build_image(mn="GRIDOS", md="SIM-100", sn="A1")
    srv = ModbusTcpServer(img).start()
    try:
        be = ModbusTcpBackend(srv.host, srv.port, operation_mode="CLOSED_LOOP")
        assert discover(be) == {1: (40002, 66), 123: (40070, 24)}
        inv = SunSpecInverter(be)
        assert inv.common()["Mn"] == "GRIDOS" and inv.common()["Md"] == "SIM-100" and inv.connected()
        inv.set_power_limit_pct(62.5)
        assert abs(inv.power_limit_pct() - 62.5) < 1e-9 and img[inv.a123 + M123["WMaxLim_Ena"]] == 1
        assert img[inv.a123 + M123["WMaxLimPct"]] == 625                 # 62.5 / 10^-1
        inv.set_power_factor(-0.95)
        assert abs(inv.power_factor() + 0.95) < 1e-9
        inv.connect(False); assert img[inv.a123 + M123["Conn"]] == 0
        for bad in (-1.0, 101.0):
            try:
                inv.set_power_limit_pct(bad); assert False
            except ValueError:
                pass
    finally:
        srv.close()


def test_sunspec_rejects_a_device_without_marker_or_model_123():
    class Bank:
        def __init__(self, d): self.d = d
        def read(self, a): return self.d.get(a, 0)
        def write(self, a, v): self.d[a] = v
    try:
        discover(Bank({})); assert False
    except ValueError:
        pass
    img = build_image()
    for a in range(40070, 40072):
        img[a] = 0xFFFF if a == 40070 else 0                            # end the chain where model 123 would start
    try:
        SunSpecInverter(Bank(img)); assert False
    except ValueError:
        pass


def test_smart_inverter_driver_over_modbus_tcp_with_a_simulated_device():
    bank = MemoryRegisterBank(rating_w=100_000.0, available_w=100_000.0, ramp_pct_s=50.0)
    srv = ModbusTcpServer(bank).start()
    try:
        inv = SmartInverterDriver("pv1", ModbusTcpBackend(srv.host, srv.port, operation_mode="CLOSED_LOOP"), 100_000.0)
        inv.limit_to_mw(0.04)
        for _ in range(30):
            bank.tick(0.5)
        w = {m.point.split("/")[-1]: m.value for m in inv.read()}["W"]
        assert abs(w - 40_000) < 50
    finally:
        srv.close()


# ----------------------------------------------------------------------------- PMU session over TCP
def test_pmu_tcp_session_config_handshake_stream_fragmentation_and_corruption():
    cfg = PmuConfig("BUS39", 7, ("V1", "I1"), (), 0, 50, 1_000_000, 50)
    srv = PmuTcpServer(cfg, lambda t: ([(1.0, 0.1 * t), (0.3, -0.2)], 50.0 - 0.01 * t, -0.01), corrupt_every=10)
    try:
        cl = PmuTcpClient(srv.host, srv.port, 7)
        got = cl.handshake()
        assert got.station == "BUS39" and got.phasors == ("V1", "I1") and got.data_rate == 50
        ms = cl.read(1.2)
        f = [m for m in ms if m.point.endswith("/freq")]
        sent = srv.frames_sent
        assert len(f) >= 40 and sent - len(f) <= sent // 10 + 2        # only the corrupted frames (every 10th) are lost
        assert all(49.4 < m.value < 50.01 for m in f)                   # a corrupted frame never yields a wrong value
        ts = [m.ts for m in f]
        assert all(b > a for a, b in zip(ts, ts[1:]))
        cl.close()
    finally:
        srv.close()


def test_pmu_command_frame_roundtrip_and_crc():
    fr = encode_command(7, CMD_ON)
    assert decode_command(fr) == (7, CMD_ON)
    bad = bytearray(fr); bad[-1] ^= 1
    try:
        decode_command(bytes(bad)); assert False
    except PmuError:
        pass


# ----------------------------------------------------------------------------- kinetic loop over a real UDP socket
def test_goose_command_path_over_udp_loopback_is_measured_and_lossless():
    r = measure_goose_loopback(200)
    assert r["lost"] == 0 and r["end_to_end_us_p50"] < 5_000 and r["decision_us_p50"] < r["end_to_end_us_p50"]


# ----------------------------------------------------------------------------- sourced data + loaders
def test_fx_snapshot_is_consistent_between_independent_sources_and_pegs():
    fx = FxTable.from_snapshot(os.path.join(DATA, "fx_snapshot_2026-11.csv"))
    usd_inr = float(fx.rate("USD", "INR"))
    implied = float(fx.rate("USD", "NPR")) / float(fx.rate("INR", "NPR"))         # Nepali quote / NPR-INR peg
    assert abs(usd_inr - implied) / implied < 0.005                                # two independent sources agree within 0.5 %
    assert abs(float(fx.rate("USD", "BDT")) - 124.0) < 2.0 and float(fx.rate("INR", "NPR")) == 1.6
    assert 1.2 < float(fx.rate("INR", "BDT")) < 1.45 and fx.as_of[("USD", "INR")].startswith("2026-11")


def test_settlement_instructions_export_matches_the_journal():
    fx = FxTable.from_snapshot(os.path.join(DATA, "fx_snapshot_2026-11.csv"))
    c = ClearingNode(fx)
    c.settle("pkt-1", ("IN:gen", "INR"), ("BD:pdb", "BDT"), "100", "4500")
    c.settle("pkt-2", ("IN:gen", "INR"), ("NP:nea", "NPR"), "50", "4200")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "instr.csv")
        assert settlement_instructions_csv(c, p) == 2
        rows = [l.split(",") for l in open(p).read().strip().splitlines()[1:]]
    assert [r[0] for r in rows] == ["pkt-1", "pkt-2"] and rows[0][3] == "BDT" and rows[0][6] == "INR" and rows[0][7] == "450000.00"
    assert rows[1][3] == "NPR" and 336000.0 < float(rows[1][4]) < 336001.0                 # 210,000 INR x 1.6 + the micro-fee


def test_festival_calendar_file_filters_by_region_and_confidence():
    p = os.path.join(DATA, "festival_calendar_2026_2027.csv")
    start = dt.date(2026, 1, 1)
    all_ = FestivalCalendar.from_csv(p, start)
    fixed_bd = FestivalCalendar.from_csv(p, start, region="BD", min_confidence="fixed")
    sourced_in = FestivalCalendar.from_csv(p, start, region="IN", min_confidence="sourced")
    assert (dt.date(2026, 11, 8) - start).days in sourced_in.days and (dt.date(2027, 3, 22) - start).days in sourced_in.days
    assert (dt.date(2026, 12, 16) - start).days in fixed_bd.days and (dt.date(2027, 3, 9) - start).days not in fixed_bd.days
    assert (dt.date(2027, 3, 9) - start).days in all_.days and len(all_.days) >= 20


# ----------------------------------------------------------------------------- physical solar, weather, additive forecaster
def test_solar_position_and_clear_sky_physics():
    h = np.arange(24)
    apr = clear_sky_ghi(h, 26.0, start_doy=120)
    dec = clear_sky_ghi(h, 26.0, start_doy=355)
    assert apr[:5].max() == 0 and apr[19:].max() == 0 and 950 < apr[12] < 1080       # ~1000 W/m2 at local noon in spring at 26 N
    assert 550 < dec[12] < 720 and dec[12] < apr[12]                                 # winter noon lower
    assert np.argmax(apr) in (11, 12) and apr.sum() / 1000 > 7.5                       # > 7.5 kWh/m2/day clear-sky in April
    cz = solar_position(172, 12.0, 23.44)                                            # solstice, Tropic of Cancer, solar noon -> sun overhead
    assert cz > 0.998
    assert np.all(clear_sky_ghi(h, 26.0, cloud=np.full(24, 0.9), start_doy=120) < 0.5 * apr + 1e-9)


def test_policy_solar_shape_is_physical_and_bounded():
    s = solar_shape()
    assert s.max() == 1.0 or 0.9 < s.max() <= 1.0
    assert s[:6].max() == 0 and s[19:].max() == 0 and np.argmax(s) in (11, 12, 13)
    assert solar_shape(doy=355).sum() < solar_shape(doy=120).sum()


def test_synthetic_weather_has_plausible_statistics_and_a_monsoon():
    w = synthetic_weather(24 * 365, 26.0, 1, seed=3)
    assert 0.15 < w["cloud"].mean() < 0.45 and 0 <= w["cloud"].min() and w["cloud"].max() <= 1
    jul, jan = slice(24 * 180, 24 * 210), slice(0, 24 * 30)
    assert w["cloud"][jul].mean() > w["cloud"][jan].mean() + 0.2
    assert w["ghi"][jul].mean() < clear_sky_ghi(np.arange(24 * 30), 26.0, start_doy=181).mean()
    assert 4.0 < w["wind_ms"].mean() < 6.5 and w["temp_c"].min() > 0 and w["temp_c"].max() < 48


def test_additive_forecaster_learns_the_festival_effect_without_lags():
    tr, te = 300, 45
    ev = demo_events(tr + te)
    t, temp, load = load_with_events(REGIONS["NP"], (tr + te) * 24, ev, seed=1)
    cal = FestivalCalendar(dict(ev))
    sp = tr * 24
    evm = np.isin(t[sp:] // 24, list(ev))
    no = AdditiveForecaster(use_festival=False).fit(t[:sp], temp[:sp], load[:sp], cal)
    yes = AdditiveForecaster(use_festival=True).fit(t[:sp], temp[:sp], load[:sp], cal)
    m_no, m_yes = (mape(load[sp:][evm], m.predict(t[sp:], temp[sp:], cal)[evm]) for m in (no, yes))
    assert m_yes < 3.0 and m_yes < 0.25 * m_no and mape(load[sp:], yes.predict(t[sp:], temp[sp:], cal)) < 3.0


# ----------------------------------------------------------------------------- macro system on the sourced anchors
def test_south_asia_monsoon_nepal_exports_bangladesh_imports_at_the_published_limits():
    R, L = south_asia_system("monsoon")
    p = plan_macro(R, L)
    assert p.balance_error_mw < 1e-6 and p.saving > 0
    assert p.flows[("IN", "NP")].min() >= -1650 - 1e-6 and p.flows[("IN", "NP")].max() <= 1400 + 1e-6      # published 1,650 export / 1,400 import
    assert p.flows[("IN", "NP")][12] < -1600                                          # midday: Nepal exports at the limit
    assert np.all(p.flows[("IN", "BD")] <= 2560 + 1e-6) and p.flows[("IN", "BD")].min() >= -1e-6 and p.flows[("IN", "BD")].max() > 2500
    assert p.flows[("NP", "BD")].max() <= 60 + 1e-6
    iso = plan_macro(R, [])
    assert p.unserved["BD"].sum() < 0.15 * iso.unserved["BD"].sum()                  # trade removes most of Bangladesh's shortfall


def test_south_asia_winter_nepal_imports_in_the_evening():
    R, L = south_asia_system("winter")
    p = plan_macro(R, L)
    assert p.balance_error_mw < 1e-6
    assert p.flows[("IN", "NP")][19:23].max() > 400 and p.dispatch["NP"].sum() >= 0   # dry season: Nepal buys at the evening peak
    try:
        south_asia_system("spring"); assert False
    except ValueError:
        pass
