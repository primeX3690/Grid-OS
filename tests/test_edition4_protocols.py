"""RENEWABLE_EV_VPP edition: SunSpec inverter decode and OCPP 2.0.1 smart-charging (subset; see module docstrings for what is NOT covered)."""
import json

import numpy as np
import pytest

from gridos.l1_twin import sunspec_models as SS
from gridos.l4_ai import ocpp_smart_charging as OC


def _block(w=5000, sf_w=0, v=2300, sf_v=-1, hz=5002, sf_hz=-2, st=4):
    body = [0] * 50
    body[0], body[1], body[2], body[3], body[4] = 215, 72, 71, 72, 0xFFFF            # A=21.5 A with sf -1 stored as raw 215, sf=-1
    body[4] = 0xFFFF                                                                   # int16 -1
    for i in (8, 9, 10):
        body[i] = v
    body[11] = sf_v & 0xFFFF
    body[12], body[13] = w, sf_w & 0xFFFF
    body[14], body[15] = hz, sf_hz & 0xFFFF
    body[22], body[23], body[24] = 0, 123456, 0
    body[27], body[28], body[29], body[30] = 7500, 0xFFFF, 5100, 0
    body[31], body[35], body[36] = 410, 0xFFFF, st
    return [0x5375, 0x6E53, 1, 66] + [0] * 66 + [103, 50] + body + [0xFFFF, 0]


def test_sunspec_decodes_with_scale_factors_and_skips_other_models():
    r = SS.decode_inverter(_block())
    assert r["model"] == 103 and r["ac_power_w"] == 5000 and r["frequency_hz"] == pytest.approx(50.02) and r["phase_voltage_v"] == pytest.approx([230.0] * 3)
    assert r["phase_current_a"][0] == pytest.approx(7.2) and r["state"] == "MPPT" and r["energy_wh"] == 123456 and r["dc_voltage_v"] == 7500 * 0.1
    assert SS.find_models(_block()).keys() == {1, 103}


def test_sunspec_not_implemented_sentinels_and_bad_blocks():
    b = _block(); base = 4 + 66 + 2
    b[base + 12] = 0x8000
    assert SS.decode_inverter(b)["ac_power_w"] is None
    with pytest.raises(SS.SunSpecError, match="marker"):
        SS.decode_inverter([1, 2, 3, 4, 5])
    with pytest.raises(SS.SunSpecError, match="runs past"):
        SS.find_models(_block()[:100])
    short = [0x5375, 0x6E53, 103, 10] + [0] * 10 + [0xFFFF, 0]
    with pytest.raises(SS.SunSpecError, match="too short"):
        SS.decode_inverter(short)
    with pytest.raises(SS.SunSpecError, match="no inverter"):
        SS.decode_inverter([0x5375, 0x6E53, 1, 2, 0, 0, 0xFFFF, 0])


def test_fleet_optimiser_meets_energy_respects_limits_and_prefers_cheap_hours():
    T = 32
    price = np.where(np.arange(T) < 16, 0.30, 0.10)                               # cheap in the second half
    evs = [OC.Ev(1, 20.0, 0, 32), OC.Ev(2, 15.0, 4, 28, max_kw=7.4)]
    r = OC.optimise_fleet(evs, price, np.full(T, 14.0))
    s = r["schedule_kw"]
    assert r["feasible"] and np.allclose(s.sum(axis=1) * 0.25, [20.0, 15.0], atol=1e-6) and np.all(s.sum(axis=0) <= 14.0 + 1e-9)
    assert np.all(s[1][:4] == 0) and np.all(s[1][28:] == 0) and s[:, 16:].sum() > 2 * s[:, :16].sum()
    tight = OC.optimise_fleet([OC.Ev(1, 50.0, 0, 4, 11.0)], price, np.full(T, 14.0))
    assert not tight["feasible"]                                                    # 11 kW x 1 h < 50 kWh: reported, not faked


def test_set_charging_profile_message_is_valid_ocpp_and_merges_equal_periods():
    sched = np.array([0, 0, 7.4, 7.4, 7.4, 3.0])
    m = OC.build_set_charging_profile(2, sched, 900, uid="abc")
    assert m[0] == 2 and m[2] == "SetChargingProfile" and m[3]["evseId"] == 2
    per = m[3]["chargingProfile"]["chargingSchedule"][0]["chargingSchedulePeriod"]
    assert [p["startPeriod"] for p in per] == [0, 1800, 4500] and [p["limit"] for p in per] == [0.0, 7400.0, 3000.0]
    OC.validate_call(json.dumps(m))
    bad = json.loads(json.dumps(m))
    for mut, frag in ((lambda x: x[3]["chargingProfile"].update(chargingProfilePurpose="Nope"), "Purpose"), (lambda x: x[3]["chargingProfile"]["chargingSchedule"][0]["chargingSchedulePeriod"][1].update(startPeriod=0), "increasing"),
                      (lambda x: x[3]["chargingProfile"]["chargingSchedule"][0]["chargingSchedulePeriod"][0].update(limit=-1), "limit"), (lambda x: x[3].update(evseId=-1), "evseId"),
                      (lambda x: x[3]["chargingProfile"]["chargingSchedule"][0].update(chargingRateUnit="kW"), "Unit")):
        b = json.loads(json.dumps(bad)); mut(b)
        with pytest.raises(OC.OcppError, match=frag):
            OC.validate_call(b)
    with pytest.raises(OC.OcppError):
        OC.validate_call([9, "x", "y"])
