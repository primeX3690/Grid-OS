from gridos.sim.scenarios import cross_border, mesh_partition_recovery, network_down


def test_total_network_outage_is_survived_locally():
    r = network_down()
    assert r["blackout_avoided"] and r["mesh_connectivity_during_outage"] == 0.0
    assert r["autonomous_events"] and abs(r["f_final_hz"] - 50) < 0.1
    assert r["max_dev_before_resume"] < 0.2            # recovered with NO remote help


def test_mesh_partition_diverges_then_converges():
    r = mesh_partition_recovery()
    assert r["links_cut"] > 0 and r["diverged_during_split"]
    assert r["converged_after_heal"] and r["acyclic"] and r["txs_reconciled"] > 0


def test_carbon_entries_replicated_on_dag():
    x = cross_border()
    assert x["carbon_txs_on_every_ledger"] == len(x["carbon"].entries) > 0
