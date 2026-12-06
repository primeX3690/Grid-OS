import numpy as np
import pytest
from gridos.l1_twin import distance_relay as D
from gridos.l1_twin import ne39
from gridos.l1_twin.machine import SMIB, MachineParams, OELParams, PSSParams


@pytest.fixture(scope="module")
def net():
    return ne39.load()


def test_bolted_fault_apparent_impedance_is_the_fraction_of_the_line(net):
    fm = D.FaultModel(net)
    for k in (0, 5, 17):
        zl = D._zline(net, k)
        for m in (0.2, 0.5, 0.8):
            za, _ = fm.apparent(k, m, "f"); zb, _ = fm.apparent(k, m, "t")
            assert abs(za - m * zl) < 0.02 * abs(zl) and abs(zb - (1 - m) * zl) < 0.02 * abs(zl)


def test_zone1_80_percent_instantaneous_zone2_120_percent_300ms(net):
    s = D.RelaySettings()
    zl = D._zline(net, 0)
    assert D.trip_time(0.5 * zl, zl, s) == 0.020 and D.trip_time(0.9 * zl, zl, s) == 0.300 and D.trip_time(1.19 * zl, zl, s) == 0.300 and D.trip_time(1.3 * zl, zl, s) == float("inf")
    r = D.line_study(net, s)
    assert 0.55 <= r["mean_fast_share"] <= 0.65 and 0.35 <= r["mean_slow_share"] <= 0.45          # the middle 60 % is cleared by Zone 1 at both ends, the 2 x 20 % end zones in 300 ms
    assert max(x["worst_clear_s"] for x in r["rows"]) == 0.300


def test_permissive_overreach_scheme_clears_the_end_zones_in_tens_of_milliseconds(net):
    r = D.line_study(net, D.RelaySettings(pott=True))
    assert r["mean_slow_share"] == 0.0 and max(x["worst_clear_s"] for x in r["rows"]) == pytest.approx(0.045)


def test_quadrilateral_sees_resistive_faults_that_a_mho_misses(net):
    mho = D.line_study(net, D.RelaySettings(characteristic="mho"), rf_frac=0.3)
    quad = D.line_study(net, D.RelaySettings(characteristic="quad"), rf_frac=0.3)
    u = lambda r: float(np.mean([x["unseen"] for x in r["rows"]]))
    assert u(mho) > 0.9 and u(quad) < 0.1 and quad["mean_fast_share"] > 0.4 > mho["mean_fast_share"]


def test_zone2_overreach_into_short_adjacent_lines_needs_a_longer_delay(net):
    c = D.zone2_coordination(net)
    assert c["conflicts"] and c["recommended_t2_s"] == pytest.approx(0.45)
    assert all(x["z2_reach_into_adjacent"] >= 0.8 for x in c["conflicts"])
    assert len(D.zone2_coordination(net, D.RelaySettings(z2_pct=105.0))["conflicts"]) < len(c["conflicts"])                 # a smaller Zone 2 reach removes conflicts


def test_load_encroachment_check_is_clear_at_the_stated_ratings_and_trips_when_the_rating_is_unrealistic(net):
    assert D.load_encroachment(net)["count"] == 0
    big = net.copy(); big.branch[:, 6] *= 25.0
    assert D.load_encroachment(big)["count"] > 0


# ---- OEL ------------------------------------------------------------------------------------------------------------------------
def test_oel_inverse_time_characteristic():
    o = OELParams()
    assert o.k == pytest.approx((1.5 ** 2 - 1.15 ** 2) * 10.0)
    assert o.trip_time_s(1.5) == pytest.approx(10.0) and o.trip_time_s(1.15) == float("inf") and o.trip_time_s(1.3) == pytest.approx(25.238, abs=0.01)
    assert o.trip_time_s(1.3) > o.trip_time_s(1.4) > o.trip_time_s(1.5)


def _run(vinf, oel: bool, T=60.0):
    m = SMIB(oel=OELParams(enabled=oel), pss=PSSParams(enabled=True), mp=MachineParams(p0=0.9))
    m.vinf = vinf
    top = 0.0
    for _ in range(int(T / 0.005)):
        m.step(0.005)
        top = max(top, m.x[4] / m.if_rated)
    return m, top


def test_oel_forces_the_field_back_to_the_continuous_value_after_the_thermal_time():
    m, top = _run(0.80, True, 45.0)
    ev = [e for e in m.oel_events if e[1] == "OEL_ACTIVE"]
    assert ev and 8.0 < ev[0][0] < 40.0                                          # inverse time: a deeper voltage dip trips sooner
    assert m.x[4] / m.if_rated == pytest.approx(1.15, abs=0.01) and top <= 1.5 + 1e-3
    assert m.outputs()["vt_mag"] < 0.9                                           # the price: the terminal voltage sags once the limiter acts
    plain, top_plain = _run(0.80, False, 45.0)
    assert plain.oel_events == [] and plain.x[4] / plain.if_rated > 1.3
    t_deep = ev[0][0]
    m2, _ = _run(0.85, True, 60.0)
    t_mild = next(e[0] for e in m2.oel_events if e[1] == "OEL_ACTIVE")
    assert t_mild > t_deep
