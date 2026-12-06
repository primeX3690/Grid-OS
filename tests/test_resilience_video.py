import math

import numpy as np
import pytest

from gridos.datacenter.availability import Params, availability, itic_ok, ride_through, sensitivity_beta
from gridos.l1_twin import ne39
from gridos.l1_twin.resync import SrfPll, SyncWindow, inrush_pu, resync, sync_check, three_phase, wrap_deg
from gridos.l4_ai.microgrid import Zone, simulate
from gridos.l4_ai.p2p_market import Unit, clear, format_log
from gridos.l5_intel.fdi import DcEstimator, agc_under_fdi, crosscheck, dc_model, stealth_attack
from gridos.sim.live_replay import campaign, run


# ---------------------------------------------------------------- data-centre availability
def test_availability_improves_with_redundancy_and_five_nines_needs_2n():
    a = {t: availability(t) for t in ("N", "N+1", "2N")}
    assert a["N"]["downtime_min_per_year"] > a["N+1"]["downtime_min_per_year"] > a["2N"]["downtime_min_per_year"]
    assert a["N+1"]["downtime_min_per_year"] > 5.26 > a["2N"]["downtime_min_per_year"]
    assert a["2N"]["availability"] == pytest.approx(1 - a["2N"]["downtime_min_per_year"] / 525600, abs=1e-9)
    with pytest.raises(ValueError):
        availability("3N")


def test_common_cause_failures_defeat_independence():
    s = sensitivity_beta((0.0, 0.05, 0.2))
    assert s[0.0] < s[0.05] < s[0.2] and s[0.2] > 5.26
    assert availability("N", Params(grid_outages_per_year=20.0))["downtime_min_per_year"] > availability("N")["downtime_min_per_year"]


def test_ride_through_is_a_hardware_property():
    assert ride_through(0.5, 0.2, "double_conversion_ups")["ok"] and ride_through(0.5, 0.2, "static_transfer_switch")["ok"]
    assert not ride_through(0.5, 0.2, "mechanical_ats")["ok"] and not ride_through(0.0, 0.2, "generator_start_and_load")["ok"]
    assert itic_ok(0.75, 0.3) and not itic_ok(0.5, 0.3) and itic_ok(0.85, 5.0) and not itic_ok(0.75, 5.0)


# ---------------------------------------------------------------- resync
def test_pll_locks_to_frequency_and_follows_a_step():
    fs = 10000.0; v = three_phase(50.0, 0.7, 1.0, int(fs * 1.2), fs, (0.5, 50.5)); p = SrfPll(fs)
    f = [p.step(*row)[1] for row in v]
    assert abs(f[3000] - 50.0) < 0.05 and abs(f[-1] - 50.5) < 0.05
    th_err = abs(wrap_deg(math.degrees(p.theta - (0.7 + 2 * math.pi * (50.0 * 0.5 + 50.5 * 0.7)))))
    assert th_err < 5.0                                                                          # locked to the phase of the sine reference


def test_sync_check_windows_and_predicted_angle():
    assert sync_check(0.02, 0.03, 3.0)[0]
    assert sync_check(0.02, 0.3, 3.0)[1] == "slip frequency" and sync_check(0.12, 0.0, 0.0)[1] == "voltage difference"
    assert sync_check(0.0, 0.06, 9.0)[1] == "predicted angle at close" and sync_check(0.0, -0.06, 9.0)[0]       # the same angle closes if the angle is shrinking
    assert inrush_pu(180.0) == pytest.approx(20.0) and inrush_pu(0.0) == 0.0


@pytest.mark.parametrize("f0,fg,phi", [(49.70, 50.02, 120.0), (50.30, 50.0, -90.0), (49.95, 50.05, 170.0)])
def test_resync_closes_inside_the_window_from_any_start(f0, fg, phi):
    w = SyncWindow(dphi_deg=5.0); r = resync(f_island0=f0, f_grid=fg, dphi0_deg=phi, w=w)
    assert r["closed"] and sync_check(0.03, r["f_island_hz"] - fg, r["dphi_deg"], w)[0]
    assert r["inrush_pu"] < 0.2 * r["inrush_if_closed_at_start_pu"] + 1.0 and r["t_close_s"] < 30.0


# ---------------------------------------------------------------- microgrid
def test_microgrid_planned_vs_unplanned_vs_no_storage():
    p, u, n = simulate(Zone(), "planned"), simulate(Zone(), "unplanned"), simulate(Zone(), "unplanned", use_bess=False)
    assert p["survived"] and p["f_min_hz"] > 49.9 and p["shed_mw"] == 0.0
    assert u["survived"] and 47.5 < u["f_min_hz"] < p["f_min_hz"] and u["shed_mw"] > 0
    assert not n["survived"]
    assert not simulate(Zone(), "unplanned", use_ufls=False)["survived"] or simulate(Zone(), "unplanned", use_ufls=False)["f_min_hz"] < u["f_min_hz"] + 1e-9
    big = simulate(Zone(local_gen_mw=40.0), "unplanned", use_bess=False)                                     # nothing imported: nothing to lose
    assert big["survived"] and big["f_min_hz"] > 49.9


# ---------------------------------------------------------------- P2P
def _units():
    return [Unit("A", 7.0, 38.0), Unit("B", 4.0, 42.0), Unit("C", -5.0, 60.0), Unit("D", -4.5, 50.0), Unit("E", -3.0, 30.0), Unit("F", -2.0, 45.0)]


CAPS = {("A", "C"): 5, ("A", "D"): 4, ("B", "D"): 4, ("B", "E"): 3, ("A", "B"): 6, ("B", "F"): 3, ("D", "F"): 3}


def test_trades_conserve_energy_and_money_and_respect_prices_and_links():
    r = clear(_units(), CAPS)
    assert sum(r["paid"].values()) == sum(r["received"].values())
    bought = {}; sold = {}
    for t in r["trades"]:
        bought[t.buyer] = bought.get(t.buyer, 0) + t.mw; sold[t.seller] = sold.get(t.seller, 0) + t.mw
        assert t.price >= 38.0 and t.mw > 0 and str(t.tokens_mwh) == f"{t.mw * 0.25:.6f}"
    assert sum(bought.values()) == pytest.approx(sum(sold.values())) and sum(sold.values()) == pytest.approx(r["traded_mw"])
    assert "E" in r["unmet_mw"]                                                                     # limit price 30 < every seller's minimum
    for (a, b), c in CAPS.items():                                                                  # no link carries more than its capacity (net flow)
        assert abs(r["link_use_mw"][(a, b)]) <= c + 1e-6
    assert len(format_log(r)) == len(r["trades"])


def test_no_trade_when_prices_do_not_cross_or_no_path():
    r = clear([Unit("S", 5.0, 80.0), Unit("B", -5.0, 40.0)], {("S", "B"): 10})
    assert r["trades"] == [] and r["unmet_mw"] == {"B": 5.0}
    r2 = clear([Unit("S", 5.0, 10.0), Unit("B", -5.0, 40.0), Unit("X", 0.0, 0.0)], {("S", "X"): 10})
    assert r2["trades"] == []


# ---------------------------------------------------------------- FDI
def _fdi():
    net = ne39.load(); H, _, _, _ = dc_model(net); n = net.n; rng = np.random.default_rng(0)
    theta = rng.normal(0, 0.1, n - 1); z = H @ theta + rng.normal(0, 0.01, H.shape[0]); E = DcEstimator(H, np.full(H.shape[0], 0.01))
    return net, H, theta, z, E, rng


def test_clean_data_passes_and_gross_false_data_is_removed():
    net, H, theta, z, E, rng = _fdi()
    assert E.estimate(z)["chi2_p"] > 0.01 and not E.detect_and_remove(z)["alarm_at_start"]
    zb = z.copy(); zb[[3, 10, 20]] += 0.5
    d = E.detect_and_remove(zb)
    assert d["alarm_at_start"] and set(d["removed"]) == {3, 10, 20} and d["final"]["chi2_p"] > 0.01
    assert np.max(np.abs(d["final"]["x"] - theta)) < 0.02                                            # the state is recovered after removal


def test_stealthy_attack_passes_the_residual_test_and_is_caught_by_pmu_crosscheck():
    net, H, theta, z, E, rng = _fdi()
    c = np.zeros(H.shape[1]); c[5] = 0.2
    zs = z + stealth_attack(H, c); d = E.detect_and_remove(zs)
    assert not d["alarm_at_start"] and d["removed"] == [] and d["final"]["x"][5] - theta[5] == pytest.approx(0.2, abs=0.02)
    pm = [5, 12, 25]
    assert crosscheck(d["final"]["x"], pm, theta[pm], 0.02)["suspect"]
    assert not crosscheck(E.estimate(z)["x"], pm, theta[pm], 0.02)["suspect"]


def test_biased_sensor_moves_the_real_frequency_and_a_median_vote_restores_it():
    clean = agc_under_fdi(bias_hz=0.0); atk = agc_under_fdi(bias_hz=0.35); fix = agc_under_fdi(bias_hz=0.35, mitigate=True)
    assert atk["f_end_hz"] < clean["f_end_hz"] - 0.03 and fix["f_end_hz"] == pytest.approx(clean["f_end_hz"], abs=1e-9)
    one = agc_under_fdi(bias_hz=0.35, n_sensors=3, attacked=2, mitigate=True)                          # two of three lying: the vote is fooled too
    assert one["f_end_hz"] < clean["f_end_hz"] - 0.03


# ---------------------------------------------------------------- live replay
def test_live_replay_is_seed_dependent_and_has_no_false_flags():
    a, b = run(1), run(2)
    assert a["events"] != b["events"] and a["false_flags"] == [] and b["false_flags"] == []
    assert a["duplicates_rejected"] > 0 and a["accepted"] > 10000


def test_theft_of_a_few_percent_is_found_and_tiny_theft_is_not_and_clean_runs_stay_clean():
    c = campaign(range(100, 124))
    big = [v for k, v in c["by_theft_fraction"].items() if k >= 0.04]; small = [v for k, v in c["by_theft_fraction"].items() if k <= 0.02]
    assert all(v["detected"] == v["runs"] for v in big) and all(v["detected"] == 0 for v in small)
    assert c["false_flag_runs"] == 0
    clean = campaign(range(300, 308), theft=False)
    assert clean["false_flag_runs"] == 0
