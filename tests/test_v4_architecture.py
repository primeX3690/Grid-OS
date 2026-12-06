"""Architecture conformance for GRID-OS V4: the layer rules are checked from the source, and the traceability table in docs/V4_ARCHITECTURE.md must point at real files."""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "gridos"
LAYERS = {"l1_twin": 1, "l2_mesh": 2, "l3_packets": 3, "l4_ai": 4, "l5_intel": 5}

# Upward imports that exist today (design debt, listed so it cannot grow silently). The set may shrink; a new entry fails the test.
KNOWN_UPWARD = {("l1_twin/ne39.py", "l3_packets"), ("l1_twin/zonegraph.py", "l4_ai"), ("l3_packets/injection.py", "l5_intel")}
# Layer 5 may read these layer-4 modules (configuration dataclasses, simulation harness, the planning-tier Plan type); it may never import controllers that actuate.
L5_ALLOWED_L4 = {"l5_intel/compliance.py": {"controllers"}, "l5_intel/fleet.py": {"controllers"}, "l5_intel/sandbox.py": {"edge_agent"}, "l5_intel/advisory.py": {"tiers"}}


def _imports(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        mods = [node.module] if isinstance(node, ast.ImportFrom) and node.module else [a.name for a in node.names] if isinstance(node, ast.Import) else []
        for m in mods:
            yield m.split(".")


def _scan():
    for p in SRC.rglob("*.py"):
        rel = p.relative_to(SRC)
        if rel.parts[0] in LAYERS:
            yield str(rel).replace("\\", "/"), LAYERS[rel.parts[0]], p


def test_no_new_upward_layer_imports():
    found = set()
    for rel, lvl, p in _scan():
        for seg in _imports(p):
            if seg[0] == "gridos" and len(seg) > 1 and seg[1] in LAYERS and LAYERS[seg[1]] > lvl:
                found.add((rel, seg[1]))
    assert found <= KNOWN_UPWARD, f"new upward imports (lower layer depends on a higher one): {sorted(found - KNOWN_UPWARD)}"


def test_layer_5_reaches_into_layer_4_only_through_the_listed_modules():
    for rel, lvl, p in _scan():
        if lvl != 5:
            continue
        for seg in _imports(p):
            if seg[0] == "gridos" and len(seg) > 2 and seg[1] == "l4_ai":
                assert seg[2] in L5_ALLOWED_L4.get(rel, set()), f"{rel} imports l4_ai.{seg[2]}: layer 5 advises, it does not call into the control layer"


def test_tier_budgets_match_the_architecture():
    from gridos.l4_ai.tiers import SPECS, Tier
    assert SPECS[Tier.FAST].period_s == (0.001, 0.010) and SPECS[Tier.FAST].deadline_s == 0.010
    assert SPECS[Tier.FAST].purposes == {"FAULT", "FREQ"}
    assert SPECS[Tier.OPERATIONAL].period_s == (0.1, 2.0) and SPECS[Tier.OPERATIONAL].purposes == {"STATE_ESTIMATION", "ACOPF", "BESS_SYNC"}
    assert SPECS[Tier.PLANNING].period_s[0] >= 60.0 and "FORECAST" in SPECS[Tier.PLANNING].purposes


def test_dual_path_constants_match_the_architecture():
    from gridos.l2_mesh.dualpath import FAST_BUDGET_S, SLOW_WINDOW_RANGE_S
    assert FAST_BUDGET_S == 0.050 and SLOW_WINDOW_RANGE_S == (1.0, 5.0)


def test_traceability_table_points_at_real_files():
    doc = (ROOT / "docs" / "V4_ARCHITECTURE.md").read_text()
    rows = [l for l in doc.splitlines() if l.startswith("|") and "`" in l]
    assert len(rows) >= 20
    paths = set(re.findall(r"`((?:src|tests|native|tools|ui)/[A-Za-z0-9_./-]+)`", doc))
    missing = [p for p in sorted(paths) if not (ROOT / p).exists()]
    assert not missing, f"docs/V4_ARCHITECTURE.md references missing files: {missing}"


@pytest.fixture(scope="module")
def demo():
    from gridos.v4_demo import run_v4
    return run_v4()


def test_end_to_end_run_satisfies_each_layer_contract(demo):
    assert demo["L1"]["balance"]["ok"] and [c[0] for c in demo["L1"]["der_commands"]] == ["d1.p", "d1.q"]
    l4 = demo["L4"]
    assert l4["reflexes"] == ["under-frequency 47.5 Hz"] and all(v["overruns"] == 0 for v in l4["tiers"].values())
    assert abs(l4["acopf_cost"] - 8081.53) < 0.5 and l4["acopf_verified_mismatch_mw"] < 1e-3
    l2 = demo["L2"]
    assert l2["fast_handshake_ms"] < 50 and l2["fast_p99_ms"] < 50 and l2["settled_txs"] == 200 and l2["signature_checks_for_settlement"] == 1
    assert l2["cross_border"]["n"] == 10 and "meter_id" not in str(l2["cross_border"]) and l2["audit_ok"]
    l3 = demo["L3"]
    assert l3["ac_max_loading"] <= 1.0011 and l3["value_eur_per_h"] > 0
    l5 = demo["L5"]
    assert l5["registry_chain_ok"] and l5["consent_audit_ok"] and "sender" not in l5["consented_view_fields"] and set(l5["planning_targets"].values()) == {180.0, 220.0, 300.0}
