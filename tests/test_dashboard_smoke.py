"""Opt-in: runs the dashboard's real JS in jsdom against a live server. Needs node and `cd tools && npm i jsdom`."""
import os
import shutil
import subprocess
import sys
import time
import pytest

pytestmark = pytest.mark.skipif(not (shutil.which("node") and os.path.isdir("tools/node_modules/jsdom")), reason="node + jsdom not installed")


def test_dashboard_js_populates_every_panel_and_acts_light_their_panels():
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "gridos.api.app:app", "--app-dir", "src", "--port", "8097", "--log-level", "warning"])
    try:
        time.sleep(6)
        r = subprocess.run(["node", "tools/dashboard_smoke.mjs", "http://127.0.0.1:8097"], capture_output=True, text=True, timeout=280)
        assert r.returncode == 0, r.stdout + r.stderr
        assert '"empty_panels": []' in r.stdout and '"act4": "p_guard"' in r.stdout and '"act7": "p_prot"' in r.stdout
    finally:
        srv.kill()
