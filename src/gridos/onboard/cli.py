"""gridos onboard --profile <country.yaml> map-tags | tune-physics | sync-protection | train-local-ai | all"""
from __future__ import annotations

import argparse
import json
import sys

from . import map_tags, sync_protection, train_local_ai, tune_physics
from .profile import ProfileError, load

STEPS = {"map-tags": map_tags.run, "tune-physics": tune_physics.run, "sync-protection": sync_protection.run, "train-local-ai": train_local_ai.run}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("gridos onboard", description="country / utility onboarding and auto-calibration")
    ap.add_argument("--profile", required=True, help="country.yaml")
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--json", action="store_true", help="machine-readable report on stdout")
    a = ap.parse_args(argv)
    try:
        prof = load(a.profile)
    except (ProfileError, OSError) as e:
        print(f"profile error: {e}", file=sys.stderr)
        return 2
    names = list(STEPS) if a.step == "all" else [a.step]
    reports, rc = [], 0
    for n in names:
        try:
            r = STEPS[n](prof)
        except Exception as e:                                         # a crashing step is a failed onboarding step, reported, never a stack trace into the pipeline
            r = {"step": n, "ok": False, "errors": [f"{type(e).__name__}: {e}"], "warnings": []}
        reports.append(r)
        rc = rc or (0 if r.get("ok") else 1)
    if a.json:
        print(json.dumps(reports, indent=2, default=str))
    else:
        for r in reports:
            print(f"[{'PASS' if r.get('ok') else 'FAIL'}] {r['step']}")
            for w in r.get("warnings", []):
                print(f"   warn: {w}")
            for e in r.get("errors", []):
                print(f"   ERROR: {e}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
