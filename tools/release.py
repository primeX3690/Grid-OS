#!/usr/bin/env python3
"""Local, offline-key release pipeline: build -> SBOM -> manifest -> Ed25519 signature -> independent verification.

    python tools/release.py keygen  --key release.key --pub release.pub        # once; keep release.key offline (0600), commit/publish release.pub
    python tools/release.py build   [--out dist]                               # sdist + wheel (SOURCE_DATE_EPOCH honoured), SBOM, release-manifest.json
    python tools/release.py sign    --key release.key [--out dist]             # writes release-manifest.json.sig
    python tools/release.py verify  --pub release.pub [--out dist]             # checks signature, every file hash, SBOM hash, version == pyproject

The manifest lists name, size and SHA-256 of every artifact plus the SBOM; the signature covers the canonical manifest bytes, so any change to
any file, or a file added or removed, fails verification. In CI (.github/workflows/release.yml) the same artifacts are additionally signed
keylessly with Sigstore and get a SLSA build-provenance attestation; the offline key is for air-gapped / on-premise delivery.
Key custody, rotation and revocation are process, not code: this script only refuses to sign with a key whose file is group/world-readable.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

ROOT = Path(__file__).resolve().parent.parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def project_version() -> str:
    return re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)


def canonical(d: dict) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def keygen(key: Path, pub: Path) -> str:
    k = Ed25519PrivateKey.generate()
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    os.chmod(key, 0o600)
    raw = k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    pub.write_text(base64.b64encode(raw).decode() + "\n")
    return hashlib.sha256(raw).hexdigest()[:16]


def build(out: Path, env_epoch: str | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("gridos-*"):
        old.unlink()
    env = dict(os.environ)
    env["SOURCE_DATE_EPOCH"] = env_epoch or env.get("SOURCE_DATE_EPOCH") or subprocess.run(["git", "log", "-1", "--format=%ct"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "1700000000"
    subprocess.run([sys.executable, "-m", "build", "--no-isolation", "--outdir", str(out), str(ROOT)], check=True, env=env, capture_output=True)
    wheel = next(out.glob("gridos-*.whl"))
    subprocess.run([sys.executable, str(ROOT / "tools" / "sbom.py"), "-o", str(out / "gridos-sbom.cdx.json"), "--wheel", str(wheel)], check=True, env=env)
    files = {p.name: {"sha256": sha256(p), "size": p.stat().st_size} for p in sorted(out.iterdir()) if p.name.startswith("gridos-")}
    manifest = {"name": "gridos", "version": project_version(), "source_date_epoch": env["SOURCE_DATE_EPOCH"], "files": files, "format": 1}
    (out / "release-manifest.json").write_bytes(canonical(manifest) + b"\n")
    return manifest


def sign(key: Path, out: Path) -> str:
    mode = key.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SystemExit(f"refusing to sign: {key} is accessible by group/others (chmod 600)")
    k = serialization.load_pem_private_key(key.read_bytes(), None)
    data = (out / "release-manifest.json").read_bytes()
    sig = k.sign(data)
    (out / "release-manifest.json.sig").write_text(base64.b64encode(sig).decode() + "\n")
    return hashlib.sha256(k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).hexdigest()[:16]


def verify(pub: Path, out: Path) -> list[str]:
    """Returns a list of problems; empty = the release verifies."""
    bad = []
    try:
        pk = Ed25519PublicKey.from_public_bytes(base64.b64decode(pub.read_text().strip()))
        data = (out / "release-manifest.json").read_bytes()
        pk.verify(base64.b64decode((out / "release-manifest.json.sig").read_text().strip()), data)
    except Exception as e:                                         # noqa: BLE001
        return [f"signature invalid or missing ({type(e).__name__})"]
    m = json.loads(data)
    present = {p.name for p in out.iterdir() if p.name.startswith("gridos-")}
    for n, meta in m["files"].items():
        p = out / n
        if not p.exists():
            bad.append(f"missing {n}")
        elif sha256(p) != meta["sha256"] or p.stat().st_size != meta["size"]:
            bad.append(f"hash mismatch {n}")
    for extra in sorted(present - set(m["files"])):
        bad.append(f"unlisted file {extra}")
    if m["version"] != project_version():
        bad.append(f"manifest version {m['version']} != pyproject {project_version()}")
    if not any(n.endswith(".whl") for n in m["files"]) or not any(n.endswith("sbom.cdx.json") for n in m["files"]):
        bad.append("release lacks a wheel or an SBOM")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["keygen", "build", "sign", "verify"])
    ap.add_argument("--key", default="release.key"); ap.add_argument("--pub", default="release.pub"); ap.add_argument("--out", default="dist")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "keygen":
        print("key id", keygen(Path(a.key), Path(a.pub)))
    elif a.cmd == "build":
        print(json.dumps(build(out), indent=1))
    elif a.cmd == "sign":
        print("signed with key id", sign(Path(a.key), out))
    else:
        problems = verify(Path(a.pub), out)
        print("OK" if not problems else "\n".join(problems))
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
