from fastapi.testclient import TestClient
from gridos.api.app import app
from gridos.sim.cli import main

c = TestClient(app)


def test_api_health_regions_codes():
    h = c.get("/health").json()
    assert h["status"] == "ok" and "pqc_active" in h
    assert {"IN", "NP", "EU", "ME"} <= set(c.get("/regions").json())
    assert "IN-IEGC" in c.get("/grid-codes").json()


def test_api_simulate_and_forecast():
    r = c.post("/simulate/cross-border").json()
    assert r["delivered_mw"] > 0 and r["carbon_chain_ok"]
    assert c.get("/forecast/NP").json()["mape_model"] < 3
    assert c.post("/simulate/nope").status_code == 404


def test_cli_runs(capsys):
    assert main(["run", "synthetic-inertia"]) == 0
    assert "with_SI" in capsys.readouterr().out


def test_dashboard_and_new_endpoints():
    assert "GRID-OS" in c.get("/").text
    pf = c.get("/powerflow/ieee30").json()
    assert pf["buses"] == 30 and pf["n_minus_1"]["islanding"] >= 1
    assert c.get("/powerflow/nope").status_code == 404
    assert c.get("/scale/benchmark?n=50000").json()["aggregation_exact"]
    assert c.get("/scale/benchmark?n=10").status_code == 400
    assert len(c.get("/sandbox/compare").json()) == 5
    assert c.get("/traces/network-down").json()["blackout_avoided"]


def test_coupled_and_comms_endpoints():
    t = c.get("/traces/coupled").json()
    assert not t["secure"]["events"] and any(e[1] == "TRIP" for e in t["stressed"]["events"])
    assert c.get("/comms").json()["poll"]["corrupt_accepted"] == 0


def test_demo_script_and_panel_endpoints_are_consistent_with_acts():
    from gridos.sim.acts import ACT_SCRIPT
    sc = c.get("/demo/script").json()
    html = c.get("/").text
    assert [a["id"] for a in sc["acts"]] == [1, 2, 3, 4, 5, 6, 7, 8] and all(a["panel"] in html for a in ACT_SCRIPT)
    assert c.get("/traces/cosim").json()["stats"]["exactly_once_in_order"]
    cas, grd = c.get("/traces/cascade").json(), c.get("/traces/guard").json()
    assert cas["trips"] and not grd["edge"]["trips"] and grd["hvdc"]["shed_mw"] == 0
    assert c.get("/traces/replay").json()["same_sequence"]
    assert c.get("/traces/voltage-hvdc").json()["worst_on"] > c.get("/traces/voltage-hvdc").json()["worst_off"]
    h = c.get("/traces/hvdc").json()
    assert h["nadir_hz"]["fault"] < h["nadir_hz"]["dyn"] - 0.05 and h["p_during_fault_mw"] == 0.0
    assert c.get("/traces/protection").json()["without_ufls"]["blackout"] and not c.get("/traces/protection").json()["with_ufls"]["blackout"]
    ad = c.get("/traces/adequacy").json()
    assert ad["derating"]["consistent"] and ad["max_line_pct"] < 100 and ad["grid_os"]["ufls_mw"] == 0


def test_cli_new_commands(capsys):
    assert main(["acts"]) == 0 and "Act 4" in capsys.readouterr().out
    assert main(["run", "cosim"]) == 0 and "exactly_once_in_order" in capsys.readouterr().out
