import pytest


@pytest.fixture(autouse=True)
def _reset_nominal_state():
    """``regionconf.activate`` pins the process-wide nominal frequency; keep tests independent of each other."""
    from gridos import nominal
    nominal.reset()
    yield
    nominal.reset()
