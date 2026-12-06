#!/usr/bin/env python
"""Known-vulnerability gate. `--python`: pip-audit on the installed environment (the dependencies the tests ran with). `--npm`: npm audit for tools/.
Exit 0 = clean, 1 = vulnerabilities found, 2 = the audit itself could not run (offline, tool missing) — CI treats 2 as failure too, a gate that cannot run is not a pass.
An allowlist file (tools/audit-allow.txt: one advisory id per line, with a comment saying why and until when) is honoured for pip-audit."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def closure(root: str = "gridos", extras: tuple = ("api", "dev", "supply")) -> dict:
    """name -> installed version for gridos and everything it pulls in (runtime deps + the chosen extras), so the audit covers OUR supply chain, not whatever else
    happens to be installed in the environment (system pip/setuptools, other tools)."""
    import re
    from importlib import metadata
    seen: dict = {}
    todo = [(root, extras)]
    while todo:
        name, ex = todo.pop()
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in seen:
            continue
        try:
            d = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[key] = d.version
        for r in d.requires or []:
            req, _, marker = r.partition(";")
            nm = re.split(r"[<>=!~\[ (]", req.strip(), 1)[0]
            if "extra ==" in marker:
                want = re.findall(r"extra\s*==\s*['\"]([\w-]+)['\"]", marker)
                if not (name == root and any(w in ex for w in want)):
                    continue
            elif marker and "python_version" not in marker and "platform" not in marker and "sys_platform" not in marker:
                continue
            todo.append((nm, ()))
    seen.pop(re.sub(r"[-_.]+", "-", root).lower(), None)
    return seen


def python_audit() -> int:
    if shutil.which("pip-audit") is None:
        print("pip-audit not installed", file=sys.stderr)
        return 2
    import tempfile
    pins = closure()
    req = pathlib.Path(tempfile.mkdtemp()) / "closure.txt"
    req.write_text("".join(f"{n}=={v}\n" for n, v in sorted(pins.items())))
    cmd = ["pip-audit", "--progress-spinner", "off", "-f", "json", "--no-deps", "--disable-pip", "-r", str(req)]
    allow = HERE / "audit-allow.txt"
    ids = [ln.split("#")[0].strip() for ln in allow.read_text().splitlines()] if allow.exists() else []
    for i in filter(None, ids):
        cmd += ["--ignore-vuln", i]
    p = subprocess.run(cmd, capture_output=True, text=True)
    try:
        rep = json.loads(p.stdout)
    except json.JSONDecodeError:
        print(p.stdout + p.stderr, file=sys.stderr)
        return 2
    bad = sorted({(d["name"], d["version"], v["id"], tuple(v.get("fix_versions") or ())) for d in rep.get("dependencies", []) for v in d.get("vulns", [])})
    for b in bad:
        print("VULNERABLE:", *b)
    print(f"pip-audit: {len(rep.get('dependencies', []))} packages checked, {len(bad)} known vulnerabilities")
    return 1 if bad else 0


def npm_audit() -> int:
    if shutil.which("npm") is None:
        print("npm not installed", file=sys.stderr)
        return 2
    p = subprocess.run(["npm", "audit", "--audit-level=high", "--json"], cwd=HERE, capture_output=True, text=True)
    try:
        meta = json.loads(p.stdout).get("metadata", {}).get("vulnerabilities", {})
    except json.JSONDecodeError:
        print(p.stdout + p.stderr, file=sys.stderr)
        return 2
    print("npm audit:", meta)
    return 1 if (meta.get("high", 0) or meta.get("critical", 0)) else 0


if __name__ == "__main__":
    rc = 0
    if "--python" in sys.argv:
        rc = max(rc, python_audit())
    if "--npm" in sys.argv:
        rc = max(rc, npm_audit())
    sys.exit(rc)
