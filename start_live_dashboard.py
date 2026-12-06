"""Build and serve the GRID-OS local dashboard on loopback."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"
BASE_URL = "http://127.0.0.1:8000"
DASHBOARD_URL = f"{BASE_URL}/ui/"


def build_ui() -> None:
    npm = shutil.which("npm")
    if npm is None:
        raise RuntimeError("Node.js/npm is required to build ui/. Install Node.js, then rerun this launcher.")
    if not (UI_DIR / "node_modules" / ".bin" / ("vite.cmd" if os.name == "nt" else "vite")).exists():
        subprocess.run([npm, "ci"], cwd=UI_DIR, check=True)
    subprocess.run([npm, "run", "build"], cwd=UI_DIR, check=True)


def wait_until_ready(server: subprocess.Popen, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    request = urllib.request.Request(DASHBOARD_URL, method="GET")
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"GRID-OS server exited with status {server.returncode}")
        try:
            with urllib.request.urlopen(request, timeout=1.0) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.25)
    raise TimeoutError(f"GRID-OS dashboard did not become ready at {DASHBOARD_URL}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="serve without opening a browser")
    args = parser.parse_args()

    build_ui()
    env = os.environ.copy()
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src_path, env.get("PYTHONPATH", ""))))
    command = [
        sys.executable, "-m", "uvicorn", "gridos.api.app:app",
        "--host", "127.0.0.1", "--port", "8000",
    ]
    try:
        server = subprocess.Popen(command, cwd=ROOT, env=env)
    except OSError as exc:
        raise RuntimeError("Could not start uvicorn; install the project's API/demo dependencies.") from exc

    try:
        wait_until_ready(server)
        print(f"GRID-OS dashboard ready: {DASHBOARD_URL}")
        print("Read-only illustrative SLD; no live breaker actuation is connected.")
        if not args.no_browser:
            webbrowser.open_new_tab(DASHBOARD_URL)
        server.wait()
    except KeyboardInterrupt:
        print("\nStopping GRID-OS dashboard server.")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError, TimeoutError) as exc:
        print(f"Launcher error: {exc}", file=sys.stderr)
        raise SystemExit(1)
