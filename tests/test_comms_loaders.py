import json
import numpy as np
import pytest
from gridos.l5_intel.compliance import GRID_CODES
from gridos.l5_intel.forecast import features
from gridos.l5_intel.loaders import load_demand_csv, load_grid_code
from gridos.sim.comms import FrameError, aggregate_under_loss, crc16_x25, decode_read_response, encode_read_response, lossy_poll


def test_crc16_x25_known_vector():
    assert crc16_x25(b"123456789") == 0x906E


def test_frame_roundtrip_and_corruption_always_detected():
    f = encode_read_response(42, 1234.5)
    assert decode_read_response(f)["value_w"] == pytest.approx(1234.5)
    for i in range(1, len(f) - 1):
        bad = bytearray(f); bad[i] ^= 0x10
        with pytest.raises(FrameError):
            decode_read_response(bytes(bad))


def test_lossy_poll_retries_and_never_accepts_corruption():
    r = lossy_poll(2000, p_loss=0.2, p_corrupt=0.1, retries=3)
    assert r["read_success"] > 0.99 and r["corrupt_accepted"] == 0 and r["avg_attempts"] > 1.1


def test_baseline_estimation_beats_counting_zeros():
    rows = aggregate_under_loss(200_000, 200, losses=(0.2,))
    assert rows[0]["raw_error_pct"] > 15 and rows[0]["estimated_error_pct"] < 0.5


def test_demand_csv_loader_interpolates_gaps(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("timestamp,load_mw,temp_c\n0,100,20\n1,,21\n2,120,\n3,130,23\n")
    h, t, load, q = load_demand_csv(str(p))
    assert q["interpolated_load_values"] == 1 and load[1] == pytest.approx(110) and not np.isnan(t).any()
    assert features(h.astype(float), t, load).shape[0] == 4


def test_grid_code_loader_registers_and_defaults_unverified(tmp_path):
    d = json.loads(open("data/templates/grid_code_template.json").read())
    p = tmp_path / "c.json"; p.write_text(json.dumps(d))
    code = load_grid_code(str(p))
    assert GRID_CODES["XX-GRIDCODE"] is code and code.verified is False
    GRID_CODES.pop("XX-GRIDCODE")
