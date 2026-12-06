"""Design-note part 2, Layer 1: packet header, quantization + PLL, injection, clearing + micro-fee, PMU / inverter drivers."""
import math
from decimal import Decimal

import numpy as np

from gridos.common.types import EnergyPacket, GenKind, Priority
from gridos.l1_twin.area import Area
from gridos.l1_twin.components import Battery, Generator
from gridos.l1_twin.pmu import (MemoryRegisterBank, PmuConfig, PmuDriver, PmuError, PmuStream, SmartInverterDriver, crc_ccitt,
                                decode_config, decode_data, encode_config, encode_data, frames_from_buffer)
from gridos.l1_twin.telemetry import TelemetryHub
from gridos.l2_mesh.crypto import Identity
from gridos.l3_packets.clearing import ClearingError, ClearingNode, FeeSchedule, FxTable
from gridos.l3_packets.header import FLAG_HOLDOVER, GpsClock, HeaderError, PacketHeader, ProtocolRegistry, header_for
from gridos.l3_packets.injection import InjectionThrottle, tag_generation
from gridos.l3_packets.quantizer import EnergyQuantizer, PacketClock, SinglePhasePLL


# ----------------------------------------------------------------------------- 1. header
def test_header_is_64_bytes_roundtrips_and_has_unique_ids():
    reg = ProtocolRegistry()
    p = EnergyPacket("IN", "NP", 120.0, 900.0, Priority.CRITICAL, green_only=True)
    h = header_for(p, reg, GpsClock(), seq=7, sector="hospital")
    raw = h.pack(reg)
    assert len(raw) == 64
    h2 = PacketHeader.unpack(raw, reg)
    assert (h2.src, h2.dst, h2.sector, int(h2.priority), h2.seq) == ("IN", "NP", "hospital", 0, 7)
    assert h2.energy_wh == 30_000_000 and h2.verify(reg)
    ids = {header_for(p, reg, GpsClock(), seq=7).id_hex for _ in range(500)}
    assert len(ids) == 500                                                       # same fields, still unique (nonce)


def test_header_microsecond_timestamp_and_holdover_flag():
    reg = ProtocolRegistry()
    p = EnergyPacket("IN", "NP", 1.0)
    a, b = header_for(p, reg, GpsClock()), header_for(p, reg, GpsClock(locked=False, holdover_class=3))
    assert a.ts_us > 1.6e15 and a.time_quality == 0
    assert b.flags & FLAG_HOLDOVER and b.time_quality == 3


def test_header_tamper_and_signature():
    reg, ident = ProtocolRegistry(), Identity("IN-gw")
    h = header_for(EnergyPacket("IN", "NP", 50.0, priority=Priority.NORMAL), reg, GpsClock(), 1, signer=ident)
    raw = h.pack(reg)
    assert len(raw) == 128 and PacketHeader.unpack(raw, reg).verify(reg, ident.public)
    assert not PacketHeader.unpack(raw, reg).verify(reg, Identity("evil").public)      # wrong key
    for off in (10, 20, 30, 45, 55):                                                    # any flipped header bit is caught
        bad = bytearray(raw); bad[off] ^= 0x01
        assert not PacketHeader.unpack(bytes(bad), reg).verify(reg, ident.public)
    try:
        PacketHeader.unpack(b"\x00" * 64, reg)
        assert False
    except HeaderError:
        pass


# ----------------------------------------------------------------------------- 2. quantization
def test_quantizer_conserves_energy_exactly():
    q = EnergyQuantizer(1.0)
    rng = np.random.default_rng(0)
    for _ in range(5000):
        q.push_power(rng.uniform(-5, 50), rng.uniform(0.01, 3))
    assert abs(q.conservation_error_kwh) < 1e-6
    assert 0 <= q.residual_kwh < 1.0 or q.residual_kwh < 0


def test_pll_locks_and_packet_ticks_follow_grid_frequency():
    fs = 10000
    t = np.arange(0, 6.0, 1 / fs)
    f_t = np.where(t < 2.5, 50.0, 49.7)
    ph = 2 * np.pi * np.cumsum(f_t) / fs
    th = np.array(SinglePhasePLL(fs).run(np.cos(ph + 0.5)))
    err = ((th - ph + math.pi) % (2 * math.pi)) - math.pi
    assert np.ptp(err[int(1.0 * fs):int(2.4 * fs)]) < 0.05              # locked before the step
    assert np.ptp(err[int(4.5 * fs):]) < 0.05                           # and re-locked after it: no cycle slip
    clk = PacketClock(25)
    for i, v in enumerate(th):
        clk.feed(i, v)
    iv = np.diff([a for a, _ in clk.ticks]) / fs
    assert abs(iv[0] - 25 / 50.0) < 0.002 and abs(iv[-1] - 25 / 49.7) < 0.003      # tick rate moved with the grid
    # the tick sits at a fixed phase of the real grid voltage; a free-running 50 Hz clock does not
    def spread(idx):
        phase = np.array([ph[i] % (2 * math.pi) for i in idx])
        d = (phase - phase[0] + math.pi) % (2 * math.pi) - math.pi
        return float(np.ptp(d))
    pll_idx = [a_ for a_, _ in clk.ticks]
    free_idx = [int(k * 0.5 * fs) for k in range(1, 11)]
    assert spread(pll_idx[2:]) < 0.1 and spread(free_idx) > 1.0


# ----------------------------------------------------------------------------- 3. injection
def _area():
    a = Area("X")
    a.generators = [Generator("solar", GenKind.SOLAR, 100, avail=0.8, p=80.0), Generator("wind", GenKind.WIND, 50, avail=0.6, p=30.0),
                    Generator("gas", GenKind.GAS, 100, p_min=20, inertia_h=4, p=60.0, p_set=60.0)]
    a.batteries = [Battery("b", 50, 20, soc=0.5)]
    return a


def test_generation_is_tagged_at_instantaneous_output_not_nameplate():
    tags = {t.source: t for t in tag_generation(_area())}
    assert tags["solar"].mw == 80.0 and tags["solar"].green and not tags["gas"].green and tags["gas"].synchronous


def test_throttle_diverts_to_storage_then_curtails_and_balances():
    a = _area()
    r = InjectionThrottle().apply(a, limit_mw=140.0)               # offered 170, limit 140 -> 30 to remove
    assert r.limited and abs(r.balance_error_mw) < 1e-9
    assert abs(r.to_storage_mw - 20.0) < 1e-9                       # storage first (20 MW)
    assert abs(r.curtailed_mw - 10.0) < 1e-9 and r.injected_mw <= 140.0 + 1e-9
    assert a.generators[0].curtail < 1.0 and a.generators[2].p_set == 60.0      # renewable curtailed, thermal untouched
    r2 = InjectionThrottle().apply(_area(), limit_mw=500.0)
    assert not r2.limited and r2.curtailed_mw == 0.0 and r2.to_storage_mw == 0.0
    assert r.decision_us < 5000


# ----------------------------------------------------------------------------- 4. clearing + micro-fee
def _fx():
    fx = FxTable()
    fx.set("USD", "INR", "90.0")           # illustrative, supplied by the test
    fx.set("USD", "BDT", "120")
    return fx


def test_settlement_is_exact_and_zero_sum_per_currency():
    c = ClearingNode(_fx())
    e = c.settle("p1", ("IN:gen", "INR"), ("NP:nea", "NPR"), "120.5", "4500")
    assert e.meta["value_seller"] == "542250.00" and e.meta["fx"] == "1.6" and e.meta["value_buyer"] == "867600.00"
    assert all(v == 0 for v in c.zero_sum().values())
    assert c.balances[("IN:gen", "INR")] == Decimal("542250.00")
    c.settle("p2", ("IN:gen", "INR"), ("BD:pdb", "BDT"), "10", "4500")
    assert all(v == 0 for v in c.zero_sum().values()) and c.verify_chain()


def test_micro_fee_is_0_0001_percent_and_goes_to_the_operator():
    c = ClearingNode(_fx())
    e = c.settle("p1", ("IN:gen", "INR"), ("NP:nea", "NPR"), "1000", "5000")     # 5,000,000 INR sold
    fee_npr = Decimal(e.meta["fee"])
    assert abs(fee_npr - Decimal("5000000") * Decimal("1.6") * Decimal("0.000001")) <= Decimal("0.01")
    assert c.fees_collected()["NPR"] == fee_npr
    c2 = ClearingNode(_fx(), FeeSchedule(rate=Decimal("0.000001"), floor=Decimal("1.00"), currency="INR"))
    e2 = c2.settle("q", ("IN:gen", "INR"), ("IN:buyer", "INR"), "0.01", "100")   # tiny packet -> floor applies
    assert Decimal(e2.meta["fee"]) == Decimal("1.00")


def test_clearing_refuses_unknown_fx_double_settlement_and_detects_tampering():
    fx = FxTable()
    c = ClearingNode(fx)
    try:
        c.settle("p", ("IN:gen", "INR"), ("BD:pdb", "BDT"), "1", "100")
        assert False
    except ClearingError:
        pass
    assert fx.rate("INR", "NPR") == Decimal("1.6")                                  # published peg is built in
    c = ClearingNode(_fx())
    c.settle("p1", ("IN:gen", "INR"), ("NP:nea", "NPR"), "1", "100")
    try:
        c.settle("p1", ("IN:gen", "INR"), ("NP:nea", "NPR"), "1", "100")
        assert False
    except ClearingError:
        pass
    c.journal[0].meta["fee"] = "0"
    assert not c.verify_chain()


def test_revenue_hook_fires_per_packet():
    seen = []
    c = ClearingNode(_fx(), revenue_hook=seen.append)
    c.settle("a", ("IN:gen", "INR"), ("NP:nea", "NPR"), "50", "4000")
    c.settle("b", ("IN:gen", "INR"), ("NP:nea", "NPR"), "50", "4000")
    assert [x["packet_id"] for x in seen] == ["a", "b"]


# ----------------------------------------------------------------------------- 5. PMU / inverter
def test_crc_ccitt_check_vector():
    assert crc_ccitt(b"123456789") == 0x29B1


def test_pmu_config_and_data_frames_roundtrip():
    cfg = PmuConfig("BUS39", 7, ("V1", "I1"), ("P",), 2)
    c2 = decode_config(encode_config(cfg, 1_700_000_000, 0))
    assert (c2.station, c2.idcode, c2.phasors, c2.analogs, c2.digitals, c2.fnom, c2.data_rate) == \
        (cfg.station, cfg.idcode, cfg.phasors, cfg.analogs, cfg.digitals, cfg.fnom, cfg.data_rate)
    fr = encode_data(cfg, 1_700_000_000, 250_000, [(1.01, 0.1), (0.4, -0.5)], 49.97, -0.12, [12.5], [0b101, 0])
    d = decode_data(cfg, fr)
    assert abs(d.phasors[0][0] - 1.01) < 1e-6 and abs(d.freq_hz - 49.97) < 1e-4 and abs(d.rocof_hz_s + 0.12) < 1e-6
    assert d.digitals == [5, 0] and abs(d.time(1_000_000) - 1_700_000_000.25) < 1e-6


def test_pmu_rejects_corruption_and_resynchronises_a_stream():
    cfg = PmuConfig()
    fr = encode_data(cfg, 10, 0, [(1.0, 0.0), (0.5, 0.1)], 50.0, 0.0)
    bad = bytearray(fr); bad[20] ^= 0xFF
    try:
        decode_data(cfg, bytes(bad))
        assert False
    except PmuError:
        pass
    buf = bytearray(b"\x00\x01garbage" + fr + bytes(bad) + fr + fr[:10])
    got = frames_from_buffer(buf)
    assert len(got) == 2 and len(buf) == 10                                       # 2 good frames, partial one kept


def test_pmu_driver_feeds_the_telemetry_hub():
    cfg = PmuConfig("S1", 3, ("V1", "I1"))
    stream = PmuStream(cfg)
    frames = [stream.frame(100.0 + i / 50.0, [(1.0, 0.1 * i), (0.3, -0.2)], 50.0 - 0.01 * i, -0.5) for i in range(5)]
    chunks = [b"".join(frames[:3]), b"".join(frames[3:])]
    drv = PmuDriver(cfg, lambda: chunks.pop(0) if chunks else b"")
    hub = TelemetryHub(); hub.add(drv)
    assert hub.poll() == 3 * 6 and hub.poll() == 2 * 6
    assert abs(hub.latest["pmu/S1/freq"].value - 49.96) < 1e-4 and drv.bad_frames == 0


def test_smart_inverter_limit_ramp_and_register_scaling():
    bank = MemoryRegisterBank(rating_w=100_000.0, available_w=100_000.0, ramp_pct_s=50.0)
    inv = SmartInverterDriver("pv1", bank, 100_000.0)
    inv.limit_to_mw(0.05)
    bank.tick(0.5)
    mid = {m.point.split("/")[-1]: m.value for m in inv.read()}["W"]
    assert 50_000 < mid < 100_000                                                  # still ramping down
    for _ in range(20):
        bank.tick(0.5)
    vals = {m.point.split("/")[-1]: m.value for m in inv.read()}
    assert abs(vals["W"] - 50_000) < 20 and abs(vals["WMaxLimPct"] - 50.0) < 0.2
    inv.set_power_factor(-0.95)
    assert bank.read(2) >= 0x8000                                                  # signed register
    inv.connect(False)
    for _ in range(10):
        bank.tick(1.0)
    assert {m.point.split("/")[-1]: m.value for m in inv.read()}["W"] == 0.0
    try:
        inv.set_power_factor(0.0)
        assert False
    except ValueError:
        pass
