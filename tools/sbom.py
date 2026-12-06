#!/usr/bin/env python3
"""CycloneDX 1.5 SBOM for GRID-OS from the *installed* environment: the gridos distribution plus its transitive runtime dependencies
(requirements from package metadata, environment markers evaluated, optional extras selectable with --extras).

    python tools/sbom.py -o dist/gridos-sbom.cdx.json [--extras api,iec61850] [--wheel dist/gridos-0.7.0-py3-none-any.whl]

Each component carries name, version, purl, license (SPDX id when the metadata allows, else the raw string), and, for the gridos wheel when given,
its SHA-256. The dependency graph lists direct edges. `cyclonedx-py environment` (pip install cyclonedx-bom) is the reference tool; this
script exists so the SBOM can be produced with the standard library alone and is cross-checked against it in tests/test_supply_chain.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from importlib import metadata

try:
    from packaging.requirements import Requirement
except ImportError:                                               # pragma: no cover
    Requirement = None


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _license(md) -> str:
    lic = (md.get("License-Expression") or md.get("License") or "").strip()
    if lic and len(lic) < 80 and "\n" not in lic:
        return lic
    for c in md.get_all("Classifier") or []:
        if c.startswith("License ::"):
            return c.split("::")[-1].strip()
    return "NOASSERTION"


def collect(root: str = "gridos", extras: tuple = ()) -> tuple[dict, dict]:
    comps: dict = {}
    edges: dict = {}
    stack = [(norm(root), tuple(extras))]
    while stack:
        name, ex = stack.pop()
        if name in comps and not ex:
            continue
        try:
            d = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            edges.setdefault(name, set()); continue
        md = d.metadata
        comps[name] = {"name": md["Name"], "version": d.version, "license": _license(md), "purl": f"pkg:pypi/{norm(md['Name'])}@{d.version}"}
        deps = edges.setdefault(name, set())
        for r in d.requires or []:
            req = Requirement(r) if Requirement else None
            if req is None:
                continue
            if req.marker is not None:
                envs = [{"extra": e} for e in ex] or [{"extra": ""}]
                if not any(req.marker.evaluate(e) for e in envs):
                    continue
            n = norm(req.name)
            deps.add(n)
            if n not in comps:
                stack.append((n, tuple(req.extras)))
    return comps, edges


def build(root: str = "gridos", extras: tuple = (), wheel: str | None = None) -> dict:
    comps, edges = collect(root, extras)
    if norm(root) not in comps:                                   # run from a source checkout that is not installed: take the project's own entry from pyproject.toml
        import tomllib
        pj = tomllib.loads((os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pyproject.toml") and open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pyproject.toml")).read()))["project"]
        comps[norm(root)] = {"name": pj["name"], "version": pj["version"], "license": "NOASSERTION", "purl": f"pkg:pypi/{pj['name']}@{pj['version']}"}
        edges[norm(root)] = set()
        for r in pj.get("dependencies", []):
            n = norm(re.split(r"[<>=!~ ;\[]", r)[0])
            edges[norm(root)].add(n)
            for dn, de in collect(n)[0].items():
                comps.setdefault(dn, de)
            edges.update({k: v for k, v in collect(n)[1].items() if k not in edges})
    sde = os.environ.get("SOURCE_DATE_EPOCH")
    ts = datetime.fromtimestamp(int(sde), timezone.utc) if sde else datetime.now(timezone.utc)
    serial = uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(sorted((c["name"], c["version"]) for c in comps.values())))
    out_comps = []
    for n, c in sorted(comps.items()):
        item = {"type": "application" if n == norm(root) else "library", "bom-ref": c["purl"], "name": c["name"], "version": c["version"], "purl": c["purl"],
                "licenses": [{"license": {"id": c["license"]}} if re.fullmatch(r"[A-Za-z0-9.\-+]+", c["license"]) and c["license"] != "NOASSERTION" else {"license": {"name": c["license"]}}]}
        if n == norm(root) and wheel:
            item["hashes"] = [{"alg": "SHA-256", "content": hashlib.sha256(open(wheel, "rb").read()).hexdigest()}]
        out_comps.append(item)
    ref = lambda n: comps[n]["purl"]
    return {"bomFormat": "CycloneDX", "specVersion": "1.5", "serialNumber": f"urn:uuid:{serial}", "version": 1,
            "metadata": {"timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "tools": {"components": [{"type": "application", "name": "gridos-sbom", "version": "1"}]},
                         "component": next(c for c in out_comps if c["name"].lower() == root)},
            "components": [c for c in out_comps if c["name"].lower() != root],
            "dependencies": [{"ref": ref(n), "dependsOn": sorted(ref(d) for d in deps if d in comps)} for n, deps in sorted(edges.items()) if n in comps]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="-")
    ap.add_argument("--extras", default="")
    ap.add_argument("--wheel")
    a = ap.parse_args(argv)
    doc = build(extras=tuple(x for x in a.extras.split(",") if x), wheel=a.wheel)
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    if a.out == "-":
        sys.stdout.write(text)
    else:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        open(a.out, "w").write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
