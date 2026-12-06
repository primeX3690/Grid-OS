import pytest
from gridos.sim.comms_corr import estimator_study, reassociation_storm


@pytest.fixture(scope="module")
def study():
    return estimator_study(n=100_000, feeders=100, losses=(0.1, 0.2, 0.4), trials=30)


def row(study, mode, loss):
    return next(r for r in study[mode] if r["loss"] == loss)


def test_same_dark_fraction_in_both_modes(study):
    for p in (0.1, 0.2, 0.4):
        assert abs(row(study, "independent", p)["dark_fraction_mean"] - p) < 0.01
        assert abs(row(study, "correlated", p)["dark_fraction_mean"] - p) < 0.06


def test_independent_loss_is_solved_by_a_ratio_estimator_correlated_loss_is_not(study):
    for p in (0.1, 0.2, 0.4):
        assert abs(row(study, "independent", p)["global_ratio_fill"]["bias_pct"]) < 0.1
    assert abs(row(study, "correlated", 0.2)["global_ratio_fill"]["bias_pct"]) > 3.0
    assert abs(row(study, "correlated", 0.2)["global_ratio_fill"]["bias_pct"]) > 30 * abs(row(study, "independent", 0.2)["global_ratio_fill"]["bias_pct"])


def test_regional_fill_recovers_most_of_it_while_neighbours_are_lit_and_an_independent_path_is_needed_when_they_are_not(study):
    c2, c4 = row(study, "correlated", 0.2), row(study, "correlated", 0.4)
    assert abs(c2["regional_ratio_fill"]["bias_pct"]) < 0.3 * abs(c2["global_ratio_fill"]["bias_pct"])
    assert abs(c4["regional_ratio_fill"]["bias_pct"]) > 5.0                            # the whole event region is dark: nothing to interpolate from
    assert abs(c4["scada_fill"]["bias_pct"]) < 0.5 * abs(c4["regional_ratio_fill"]["bias_pct"])
    assert c2["scada_fill"]["rmse_pct"] <= c2["regional_ratio_fill"]["rmse_pct"] + 0.05


def test_raw_sum_is_always_biased_low_by_about_the_dark_fraction(study):
    for mode in ("independent", "correlated"):
        for p in (0.1, 0.2, 0.4):
            assert row(study, mode, p)["raw"]["bias_pct"] < -0.5 * p * 100


def test_association_storm_adds_exchanges_and_delay_only_when_the_dark_period_outlasts_the_timeout():
    short = reassociation_storm(dark_s=60.0)
    lls = reassociation_storm(dark_s=300.0, hls=False)
    hls = reassociation_storm(dark_s=300.0, hls=True)
    assert not short["needs_association"] and short["exchanges_per_meter"] == 1
    assert lls["exchanges_per_meter"] == 2 and hls["exchanges_per_meter"] == 3
    assert short["t_all_s"] < lls["t_all_s"] < hls["t_all_s"]
    assert hls["t_all_s"] > 2.5 * short["t_all_s"]
    wide = reassociation_storm(dark_s=300.0, hls=True, concurrency=100)
    assert wide["t_all_s"] < 0.4 * hls["t_all_s"]                                        # concurrency is the lever
