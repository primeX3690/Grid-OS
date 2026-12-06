import os

import numpy as np
import pytest
from gridos import parallel
from gridos.config import Config, ConfigError, build_driver, load_config, trip_settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sq(x):
    return x * x


def _boom(x):
    if x == 5:
        raise ValueError("five")
    return x


def _init(v):
    global _V
    _V = v


def _use(x):
    return x + _V


def test_shipped_configs_are_valid_and_match_the_specified_hardware_profile():
    prod = load_config(os.path.join(ROOT, "configs", "gridos.toml"), env={})
    assert prod.hil.module == "OP5330" and prod.hil.v_range == 10.0 and prod.hil.bits == 16 and prod.hil.backend == "udp"
    assert prod.ledger.grid_ef_kg_per_kwh_in == 0.71 and prod.ledger.renewable_ef_kg_per_kwh == 0.0 and prod.api.auth == "strict"
    assert prod.ledger.registry_header_map["serial_from"] == "Serial Number From"
    for n in ("dev", "ci"):
        load_config(os.path.join(ROOT, "configs", f"{n}.toml"), env={})
    t = trip_settings(prod)
    assert (t.f_over, t.f_under) == (50.5, 49.2)


def test_environment_overrides_and_60hz_thresholds():
    c = load_config(os.path.join(ROOT, "configs", "gridos.toml"), env={"GRIDOS__HIL__HOST": "10.9.9.9", "GRIDOS__SYSTEM__FREQ_HZ": "60", "GRIDOS__PARALLEL__WORKERS": "8"})
    assert c.hil.host == "10.9.9.9" and c.system.freq_hz == 60 and c.parallel.workers == 8
    t = trip_settings(c)
    assert (t.f_nom, t.f_over, t.f_under) == (60.0, 60.5, 59.2)


def test_invalid_config_reports_every_problem():
    with pytest.raises(ConfigError) as e:
        load_config(None, env={"GRIDOS__HIL__BITS": "24", "GRIDOS__HIL__V_RANGE": "50", "GRIDOS__SYSTEM__FREQ_HZ": "55", "GRIDOS__API__AUTH": "open", "GRIDOS__API__HOST": "0.0.0.0"})
    msg = str(e.value)
    for frag in ("hil.bits", "hil.v_range", "system.freq_hz", "api.auth = open"):
        assert frag in msg


def test_unknown_keys_and_sections_are_rejected(tmp_path):
    p = tmp_path / "x.toml"
    p.write_text("[hil]\nbogus = 1\n[nothing]\na = 1\n")
    with pytest.raises(ConfigError) as e:
        load_config(str(p), env={})
    assert "bogus" in str(e.value) and "nothing" in str(e.value)


def test_build_driver_from_config():
    d = build_driver(load_config(os.path.join(ROOT, "configs", "ci.toml"), env={}))
    assert d.profile.v_range == 10.0 and d.profile.bits == 16 and d.update({"Va": 1e5}) and len(d.backend.frames) == 1


# ---- multi-core -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_pmap_matches_serial_for_every_backend_and_keeps_order():
    items = list(range(37))
    ref = [_sq(i) for i in items]
    for be in ("serial", "thread", "process"):
        assert parallel.pmap(_sq, items, workers=3, backend=be) == ref
    assert parallel.pmap(_sq, [], workers=3) == []


def test_pmap_errors_carry_the_task_index_and_initializer_state_is_shared():
    with pytest.raises(parallel.TaskError) as e:
        parallel.pmap(_boom, range(10), workers=2, backend="process")
    assert e.value.index == 5 and isinstance(e.value.original, ValueError)
    with pytest.raises(parallel.TaskError):
        parallel.pmap(_boom, range(10), backend="serial")
    assert parallel.pmap(_use, [1, 2, 3], workers=2, backend="process", initializer=_init, initargs=(100,)) == [101, 102, 103]


def test_seeds_are_reproducible_and_distinct():
    a, b = parallel.seeds(8, 5), parallel.seeds(8, 5)
    assert a == b and len(set(a)) == 8 and parallel.seeds(8, 6) != a


def test_workers_default_from_environment(monkeypatch):
    monkeypatch.setenv("GRIDOS_WORKERS", "3")
    assert parallel.default_workers() == 3


def test_parallel_n2_ac_equals_the_serial_result():
    from gridos.l1_twin import ne39
    net = ne39.load()
    pairs = [(a, b) for a in range(0, 12) for b in range(a + 1, 14)][:60]
    s = ne39.n2_ac(net, workers=1, backend="serial", pairs=pairs)
    p = ne39.n2_ac(net, workers=2, backend="process", pairs=pairs)
    assert s["pairs_solved"] == p["pairs_solved"] and s["ac_violations"] == p["ac_violations"] and s["worst_loading_pct_of_rate_a"] == p["worst_loading_pct_of_rate_a"]
