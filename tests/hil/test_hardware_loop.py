"""Hardware-in-the-loop tests: run ONLY on the bare-metal runner that has the real-time target (`pytest -m hil` with GRIDOS_HIL=1, GRIDOS_CONFIG=configs/gridos.toml).
They are skipped everywhere else, so they never fail a laptop or a cloud runner — and they have never been run against hardware by the people who wrote them."""
import os
import time

import pytest

pytestmark = pytest.mark.hil
if os.environ.get("GRIDOS_HIL") != "1":
    pytest.skip("GRIDOS_HIL=1 not set: no real-time target on this machine", allow_module_level=True)

from gridos.config import build_driver, load_config                                                   # noqa: E402
from gridos.l1_twin.hil_driver import FixedStepLoop, IOMap                                         # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config(os.environ.get("GRIDOS_CONFIG", "configs/gridos.toml"))


def test_target_receives_a_zero_frame_and_a_ramp_without_backend_errors(cfg):
    d = build_driver(cfg)
    try:
        assert d.update({})                                                                          # all channels 0 V
        for k in range(100):
            assert d.update({"Va": 1e5 * k / 100, "Ia": 1e3 * k})
            time.sleep(cfg.hil.step_s)
        assert d.stats.backend_errors == 0 and d.dac.saturation_report() == {}
    finally:
        d.update({}); d.close()


def test_loop_holds_the_configured_step_with_few_overruns(cfg):
    d = build_driver(cfg)
    io = IOMap()
    loop = FixedStepLoop(cfg.hil.step_s, lambda k, t: io.frame(t, 1 + 0j, 0.3 + 0j), lambda k, v: d.update(v), cpu=cfg.hil.cpu, fifo_priority=cfg.hil.fifo_priority)
    st = loop.run(int(2.0 / cfg.hil.step_s))
    d.update({}); d.close()
    assert st.steps == int(2.0 / cfg.hil.step_s) and st.overruns / st.steps < 1e-3, f"{st}"           # tune cpu/fifo_priority/isolcpus until this holds
