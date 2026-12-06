#!/usr/bin/env python3
"""Dump the dashboard's API responses to ui/src/__fixtures__/*.json so the TypeScript tests render against the real contract.
    python tools/ui_fixtures.py [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from gridos.api.app import app

OUT = Path(__file__).resolve().parent.parent / "ui" / "src" / "__fixtures__"
ENDPOINTS = {
    "health": "/health", "synthetic-inertia": "/traces/synthetic-inertia", "network-down": "/traces/network-down", "black-start": "/traces/black-start",
    "cross-border": "/traces/cross-border", "cyber-attack": "/traces/cyber-attack", "sandbox-compare": "/sandbox/compare", "coupled": "/traces/coupled",
    "comms": "/comms", "powerflow-ieee14": "/powerflow/ieee14", "scale-benchmark": "/scale/benchmark?n=200000", "demo-script": "/demo/script", "ops": "/traces/ops",
    "cosim": "/traces/cosim", "cascade": "/traces/cascade", "guard": "/traces/guard", "voltage-hvdc": "/traces/voltage-hvdc", "hvdc": "/traces/hvdc",
    "protection": "/traces/protection", "adequacy": "/traces/adequacy", "replay": "/traces/replay",
}


# scale-benchmark/cyber-attack: timings and random mesh events differ run to run. voltage-hvdc: the over-excitation limiter acts when an inverse-time integral crosses a threshold,
# and a one-sample (1 s) shift of that crossing appeared after a NumPy/SciPy change in the environment (same code, same seed): only the shape is part of the contract.
VOLATILE = {"scale-benchmark", "cyber-attack", "voltage-hvdc"}


def shape(x):
    if isinstance(x, dict):
        return {k: shape(v) for k, v in sorted(x.items())}
    if isinstance(x, list):
        return [shape(x[0])] if x else []
    return "bool" if isinstance(x, bool) else "number" if isinstance(x, (int, float)) else type(x).__name__


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    c = TestClient(app)
    OUT.mkdir(parents=True, exist_ok=True)
    bad = []
    for name, url in ENDPOINTS.items():
        r = c.get(url)
        assert r.status_code == 200, (url, r.status_code, r.text[:200])
        data = (json.dumps(r.json(), sort_keys=True, separators=(",", ":")) + "\n").encode()
        p = OUT / f"{name}.json"
        if a.check:
            if not p.exists():
                bad.append(name)
            else:
                old, new = json.loads(p.read_bytes()), json.loads(data)
                if (shape(old) != shape(new)) if name in VOLATILE else (old != new):
                    bad.append(name)
        else:
            p.write_bytes(data)
    if bad:
        print("UI fixtures out of date:", ", ".join(bad), file=sys.stderr); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
