"""Synthetic demo data (every loader reads it) and the region toggle."""
import json
import shutil
from pathlib import Path

import pytest

from gridos.demo import data
from gridos.regionconf import FEATURES, PRESETS, RegionConfigError, _mini_yaml, activate, build, load_region_config

ROOT = Path(__file__).resolve().parents[1]


def test_generated_data_passes_every_loader(tmp_path):
    man = data.generate(tmp_path / "d")
    assert man["synthetic"] is True and all(k for k in man["files"])
    res = data.verify(tmp_path / "d")
    bad = [r for r in res if not r[1]]
    assert not bad, bad
    assert len(res) >= 17


def test_generation_is_deterministic(tmp_path):
    a = data.generate(tmp_path / "a", seed=5)["files"]; b = data.generate(tmp_path / "b", seed=5)["files"]
    assert {k: v["sha256"] for k, v in a.items()} == {k: v["sha256"] for k, v in b.items()}
    c = data.generate(tmp_path / "c", seed=6)["files"]
    assert a["refinery/SYN_siteA_loads.csv"]["sha256"] != c["refinery/SYN_siteA_loads.csv"]["sha256"]


def test_shipped_demo_data_is_present_synthetic_and_valid():
    d = ROOT / "data" / "demo"
    man = json.loads((d / "MANIFEST.json").read_text())
    assert man["synthetic"] is True
    assert all(p.name.startswith("SYN_") or p.parent.name == "templates" or p.suffix in (".json", ".txt") for p in d.rglob("*") if p.is_file())
    assert all(r[1] for r in data.verify(d))


def test_demo_data_has_what_the_demo_needs():
    res = {r[0]: r[2] for r in data.verify(ROOT / "data" / "demo")}
    assert "SYN-TX-04" in res["transformer/SYN_transformer_*"]                  # the planted cooling fault is the worst unit
    assert "gaps interpolated" in res["demand/SYN_demand_IN"] and " 0 gaps" not in res["demand/SYN_demand_IN"]
    assert "SYN-MTR-003" in res["meters/SYN_meters_15min"]                      # stuck register found
    assert "DEMO" in res["hydrogen/*"]                                          # the net-back value is flagged as a demo value


def test_hydrogen_netback_has_no_default_in_code():
    from gridos import refdata
    with pytest.raises(TypeError):
        refdata.h2_value_inr_per_kg("refinery_lowest")                          # the fraction must be supplied
    with pytest.raises(ValueError):
        refdata.h2_value_inr_per_kg("refinery_lowest", 0.0)


def test_loaders_refuse_corrupt_real_files(tmp_path):
    from gridos.l1_twin.transformer_thermal import load_reports_csv
    from gridos.l3_packets.curtailment_opt import load_day_csv
    p = tmp_path / "r.csv"; p.write_text("unit_id,s_rated_mva,d_theta_or_k,hg_r_k,R,x,y,tau_o_min,tau_w_min\nU1,40,52,26,6,0.8,1.3,210,abc\n")
    with pytest.raises(ValueError, match="line 2"):
        load_reports_csv(str(p))
    p.write_text("unit_id,s_rated_mva,d_theta_or_k,hg_r_k,R,x,y,tau_o_min,tau_w_min\nU1,40,52,26,6,5.0,1.3,210,10\n")
    with pytest.raises(ValueError, match="physical"):
        load_reports_csv(str(p))
    q = tmp_path / "d.csv"; q.write_text("hour,gen_mw,price\n0,1,2\n1,nan,2\n")
    with pytest.raises(ValueError):
        load_day_csv(str(q))


# ---------------------------------------------------------------- region toggle
def test_every_preset_builds_activates_and_matches_its_grid_code():
    for r in PRESETS:
        cfg = build(r); a = activate(cfg)
        assert a["f_nom"] == cfg.f_nom and a["modules_loaded"] and a["scenarios"]


def test_usa_is_60hz_with_dlr_and_datacenter_and_eu_is_50hz_with_curtailment():
    us, eu = build("USA"), build("EU")
    assert us.f_nom == 60.0 and us.features["dlr"] and us.features["datacenter_peak_shaving"] and not us.features["curtailment_optimizer"]
    assert eu.f_nom == 50.0 and eu.features["curtailment_optimizer"] and not eu.features["wildfire_psps"]
    assert activate(us)["grid_code_verified"] is False                          # the US code is illustrative and says so


def test_disabled_modules_are_not_imported():
    import subprocess, sys
    code = ("import sys; from gridos.regionconf import build, activate; a = activate(build('NEPAL'));"
            "print('gridos.datacenter.pulse' in sys.modules, 'gridos.l4_ai.wildfire_psps' in sys.modules, 'gridos.l1_twin.hvdc' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": str(ROOT / "src"), "PATH": ""}).stdout.split()
    assert out == ["False", "False", "True"]


def test_aliases_overrides_and_error_collection():
    assert build("us").region == "USA" and build("europe").region == "EU"
    assert build("USA", {"dlr": False}).features["dlr"] is False
    with pytest.raises(RegionConfigError) as e:
        build("USA", {"nonsense": True, "dlr": "yes"}, freq_hz=50)
    assert "nonsense" in str(e.value) and "must be true or false" in str(e.value) and "60 Hz" in str(e.value)
    with pytest.raises(RegionConfigError):
        build("MARS")


def test_yaml_file_env_override_and_fallback_parser(tmp_path, monkeypatch):
    f = tmp_path / "r.yaml"; f.write_text("# c\nREGION: EU\nfeatures:\n  dlr: true   # on\n  curtailment_optimizer: false\n")
    monkeypatch.delenv("GRIDOS_REGION", raising=False)
    c = load_region_config(f); assert c.region == "EU" and c.features["dlr"] and not c.features["curtailment_optimizer"]
    monkeypatch.setenv("GRIDOS_REGION", "USA"); assert load_region_config(f).region == "USA"
    assert _mini_yaml(f.read_text()) == {"REGION": "EU", "features": {"dlr": True, "curtailment_optimizer": False}}
    f.write_text("REGION: EU\nbogus: 1\n")
    monkeypatch.delenv("GRIDOS_REGION")
    with pytest.raises(RegionConfigError, match="unknown keys"):
        load_region_config(f)


def test_shipped_region_yaml_is_valid_and_every_feature_scenario_exists():
    from gridos.sim import cli
    c = load_region_config(ROOT / "configs" / "region.yaml")
    assert c.region in PRESETS
    names = set(cli.SCENARIOS + cli.V07 + cli.V08 + cli.V09 + cli.V10 + cli.V11 + cli.V12 + cli.V13)
    assert all(s in names for f in FEATURES.values() for s in f[1])
