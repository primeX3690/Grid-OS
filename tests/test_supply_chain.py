import base64
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import release as R  # noqa: E402
import sbom as S  # noqa: E402

pytest.importorskip("build")


def test_version_is_consistent_everywhere():
    import gridos
    assert gridos.__version__ == R.project_version() == "0.8.0"


def test_sbom_is_valid_cyclonedx_with_the_runtime_dependencies():
    doc = S.build(extras=("api",))
    assert doc["bomFormat"] == "CycloneDX" and doc["specVersion"] == "1.5" and doc["serialNumber"].startswith("urn:uuid:")
    names = {c["name"].lower() for c in doc["components"]}
    assert {"numpy", "scipy", "networkx", "cryptography", "fastapi", "pydantic"} <= names
    assert doc["metadata"]["component"]["name"].lower() == "gridos" and doc["metadata"]["component"]["version"] == "0.8.0"
    refs = {c["bom-ref"] for c in doc["components"]} | {doc["metadata"]["component"]["bom-ref"]}
    for dep in doc["dependencies"]:
        assert dep["ref"] in refs and set(dep["dependsOn"]) <= refs
    assert all(re.fullmatch(r"pkg:pypi/[a-z0-9\-]+@.+", c["purl"]) for c in doc["components"])


def test_sbom_matches_the_reference_tool_on_the_component_set():
    cy = shutil.which("cyclonedx-py")
    if cy is None:
        pytest.skip("cyclonedx-py not installed")
    ref = json.loads(subprocess.run([cy, "environment", "--output-format", "JSON", "--of", "JSON"], capture_output=True, text=True, check=True).stdout)
    ref_names = {c["name"].lower().replace("_", "-") for c in ref["components"]}
    mine = {c["name"].lower().replace("_", "-") for c in S.build()["components"]}
    assert mine <= ref_names                                          # everything this SBOM lists is really installed; the reference lists the whole environment
    assert {"numpy", "scipy", "cryptography", "networkx", "scikit-learn"} <= mine


@pytest.fixture(scope="module")
def released(tmp_path_factory):
    d = tmp_path_factory.mktemp("rel")
    R.keygen(d / "k", d / "k.pub")
    R.build(d / "dist", env_epoch="1700000000")
    R.sign(d / "k", d / "dist")
    return d


def test_a_signed_release_verifies(released):
    assert R.verify(released / "k.pub", released / "dist") == []
    m = json.loads((released / "dist" / "release-manifest.json").read_text())
    assert {"gridos-0.8.0-py3-none-any.whl", "gridos-0.8.0.tar.gz", "gridos-sbom.cdx.json"} <= set(m["files"])
    sbom = json.loads((released / "dist" / "gridos-sbom.cdx.json").read_text())
    wheel_hash = m["files"]["gridos-0.8.0-py3-none-any.whl"]["sha256"]
    assert sbom["metadata"]["component"]["hashes"][0]["content"] == wheel_hash         # the SBOM names the exact wheel it describes


def test_builds_are_reproducible(released, tmp_path):
    again = R.build(tmp_path / "again", env_epoch="1700000000")
    first = json.loads((released / "dist" / "release-manifest.json").read_text())["files"]
    assert again["files"]["gridos-0.8.0-py3-none-any.whl"]["sha256"] == first["gridos-0.8.0-py3-none-any.whl"]["sha256"]


@pytest.mark.parametrize("attack", ["flip_wheel", "drop_sbom", "add_file", "edit_manifest", "wrong_key", "no_sig", "stale_version"])
def test_every_tampering_is_caught(released, tmp_path, attack):
    d = tmp_path / "dist"; shutil.copytree(released / "dist", d)
    pub = released / "k.pub"
    wheel = d / "gridos-0.8.0-py3-none-any.whl"
    if attack == "flip_wheel":
        b = bytearray(wheel.read_bytes()); b[len(b) // 2] ^= 1; wheel.write_bytes(bytes(b))
    elif attack == "drop_sbom":
        (d / "gridos-sbom.cdx.json").unlink()
    elif attack == "add_file":
        (d / "gridos-0.8.0-evil.whl").write_bytes(b"x")
    elif attack == "edit_manifest":
        m = json.loads((d / "release-manifest.json").read_text()); m["files"]["gridos-0.8.0.tar.gz"]["sha256"] = "0" * 64
        (d / "release-manifest.json").write_bytes(R.canonical(m) + b"\n")
    elif attack == "wrong_key":
        R.keygen(tmp_path / "k2", tmp_path / "k2.pub"); pub = tmp_path / "k2.pub"
    elif attack == "no_sig":
        (d / "release-manifest.json.sig").unlink()
    elif attack == "stale_version":
        m = json.loads((d / "release-manifest.json").read_text()); m["version"] = "0.6.0"
        (d / "release-manifest.json").write_bytes(R.canonical(m) + b"\n")
        k = R.serialization.load_pem_private_key((released / "k").read_bytes(), None)
        (d / "release-manifest.json.sig").write_text(base64.b64encode(k.sign((d / "release-manifest.json").read_bytes())).decode())      # validly signed but for the wrong version
    assert R.verify(pub, d), f"{attack} was not detected"


def test_signing_refuses_a_world_readable_key(tmp_path):
    R.keygen(tmp_path / "k", tmp_path / "k.pub")
    (tmp_path / "k").chmod(0o644)
    (tmp_path / "dist").mkdir(); (tmp_path / "dist" / "release-manifest.json").write_text("{}")
    with pytest.raises(SystemExit, match="refusing"):
        R.sign(tmp_path / "k", tmp_path / "dist")
