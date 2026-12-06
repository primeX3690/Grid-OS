import os
import re
import shutil
import subprocess

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)


def wf(name):
    return yaml.safe_load(open(P(".github", "workflows", name)))


def triggers(d):
    return d.get(True) or d.get("on")                                    # PyYAML reads the key `on` as boolean True


def test_every_workflow_is_valid_yaml_with_jobs_and_steps():
    names = sorted(os.listdir(P(".github", "workflows")))
    assert {"ci.yml", "hil.yml", "cloud.yml", "fuzz.yml", "release.yml"} <= set(names)
    for n in names:
        d = wf(n)
        assert triggers(d) and d["jobs"], n
        for j in d["jobs"].values():
            assert "runs-on" in j and (j.get("steps") or "uses" in j), n


def test_hil_workflow_is_bound_to_the_bare_metal_runner_and_serialised():
    d = wf("hil.yml")
    j = d["jobs"]["hil"]
    assert set(j["runs-on"]) == {"self-hosted", "linux", "bare-metal", "opal-rt"} and d["concurrency"]["cancel-in-progress"] is False
    run = "\n".join(s.get("run", "") for s in j["steps"])
    assert "check_rt_host.sh" in run and "pytest -q -m hil" in run and "hil-run" in run and "safe_state" in run                    # outputs forced safe at the end
    assert j["env"]["GRIDOS_HIL"] == "1"
    assert any(s.get("if") == "always()" for s in j["steps"])


def test_cloud_workflow_shards_and_merges():
    d = wf("cloud.yml")
    assert set(d["jobs"]) == {"plan", "run", "merge"} and d["jobs"]["run"]["strategy"]["matrix"]["shard"] and d["jobs"]["merge"]["needs"] == "run"
    assert "--shard" in "\n".join(s.get("run", "") for s in d["jobs"]["run"]["steps"])


def test_ci_runs_the_audit_config_and_template_checks():
    d = wf("ci.yml")
    assert "supply-audit" in d["jobs"] and "schedule" in triggers(d)
    txt = open(P(".github", "workflows", "ci.yml")).read()
    assert "config-check" in txt and "data-check" in txt and "tools/audit.py --python" in txt


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash needed")
def test_shell_scripts_parse():
    for s in ("ci/scripts/check_rt_host.sh", "ci/scripts/deploy.sh"):
        assert subprocess.run(["bash", "-n", P(s)], capture_output=True).returncode == 0, s


def test_systemd_units_call_commands_that_exist_and_harden_the_api():
    api, hil = (open(P("ci", "systemd", f"gridos-{n}.service")).read() for n in ("api", "hil"))
    assert "gridos serve" in api and "NoAuthPrivileges" not in api and "NoNewPrivileges=true" in api and "ProtectSystem=strict" in api and "GRIDOS_AUTH=strict" in api
    assert "gridos hil-run --config /etc/gridos/gridos.toml" in hil and "CAP_SYS_NICE" in hil and "LimitRTPRIO" in hil
    from gridos.sim.cli import main
    assert main(["config-check", P("configs", "gridos.toml")]) == 0


def test_compose_and_dockerfile():
    c = yaml.safe_load(open(P("docker-compose.yml")))
    svc = c["services"]["gridos"]
    assert svc["read_only"] is True and svc["healthcheck"] and "no-new-privileges:true" in svc["security_opt"] and svc["ports"][0].startswith("127.0.0.1:")
    assert set(c["secrets"]) == {"gridos_secret", "gridos_admin_password"} and "GRIDOS_SECRET_FILE" in svc["environment"]
    df = open(P("Dockerfile")).read()
    assert re.search(r"^USER gridos", df, re.M) and "HEALTHCHECK" in df


def test_secret_files_are_read_for_the_token_key_and_admin_password(tmp_path, monkeypatch):
    from gridos.api.auth import secret_env
    f = tmp_path / "s.txt"; f.write_text("from-file\n")
    monkeypatch.setenv("X_SECRET", "from-env")
    assert secret_env("X_SECRET") == "from-env"
    monkeypatch.setenv("X_SECRET_FILE", str(f))
    assert secret_env("X_SECRET") == "from-file" and secret_env("NOPE", "d") == "d"


def test_makefile_targets_exist_for_the_new_pipeline():
    mk = open(P("Makefile")).read()
    for t in ("hil-test:", "hil-run:", "studies:", "audit:", "config-check:", "deploy:", "docker:"):
        assert t in mk
