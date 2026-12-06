import numpy as np
import pytest
from gridos.l5_intel.carbon import CarbonLedger
from gridos.l5_intel.compliance import GRID_CODES, adapt_controller, evaluate
from gridos.l5_intel.forecast import evaluate_region, shortfall_risk
from gridos.l5_intel.regions import REGIONS, generate_load
from gridos.sim.scenarios import synthetic_inertia


@pytest.mark.parametrize("code", ["IN", "NP", "EU", "ME"])
def test_forecast_beats_baseline(code):
    r = evaluate_region(REGIONS[code])
    assert r.mape_model < r.mape_naive and r.mape_model < 3.0


def test_regional_patterns_differ():
    _, tin, lin = generate_load(REGIONS["IN"], 24 * 365)
    _, teu, leu = generate_load(REGIONS["EU"], 24 * 365)
    assert lin[24 * 150: 24 * 240].mean() > lin[:24 * 60].mean() * 0.9      # India summer-heavy
    assert leu[:24 * 60].mean() > leu[24 * 170: 24 * 230].mean()           # Europe winter-heavy


def test_shortfall_risk():
    assert shortfall_risk(np.array([90, 110, 120.0]), 100)["hours_at_risk"] == 2


def test_carbon_chain_tamper_detected():
    cl = CarbonLedger()
    cl.record("p1", "UAE", "IN", 100, 900, 48, 700); cl.record("p2", "UAE", "IN", 100, 900, 48, 700)
    assert cl.verify_chain()
    cl.entries[0].avoided_t *= 2
    assert not cl.verify_chain()


def test_compliance_sandbox_adapts_and_flags():
    r = synthetic_inertia(False)
    rep_eu = evaluate(GRID_CODES["EU-SOGL"], r["f"], r["dt"])
    rep_in = evaluate(GRID_CODES["IN-IEGC"], r["f"], r["dt"])
    assert not rep_eu.compliant and rep_eu.pct_time_in_band < 100
    assert rep_in.max_deviation_hz == rep_eu.max_deviation_hz
    assert adapt_controller(GRID_CODES["EU-SOGL"]).deadband_hz < adapt_controller(GRID_CODES["NP-NEA"]).deadband_hz
    assert all(c.verified is False for c in GRID_CODES.values())
