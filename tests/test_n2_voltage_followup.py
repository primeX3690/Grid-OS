"""Time-domain (cascade model) follow-up of the AC N-2 voltage cases on the 39-bus grid."""
from gridos.l1_twin import ne39
from gridos.sim.ne39_cascade import n2_voltage_followup


def test_followup_classifies_the_three_voltage_cases():
    r = n2_voltage_followup()
    pairs = {tuple(p["pair"]): p for p in r["pairs"]}
    assert set(pairs) == {(9, 10), (9, 12), (11, 16)}                 # exactly the cases n2_ac says the DC screen misses
    assert r["collapse_cases"] == [(9, 10)] and set(r["stable_cases"]) == {(9, 12), (11, 16)}
    c = pairs[(9, 10)]
    assert not c["snapshot"]["converged"] and c["cascade"]["lost_mw"] == 5900.0 and c["first_cascade_k"] == 1.0   # voltage collapse of the whole system at base load
    for p in ((9, 12), (11, 16)):
        x = pairs[p]
        assert x["snapshot"]["converged"] and x["snapshot"]["min_vm"] < 0.90 and x["cascade"]["lost_mw"] == 0.0
        assert x["margin"]["collapse_k"] <= r["base_margin"]["collapse_k"]          # the double outage never adds margin
    assert pairs[(9, 12)]["first_cascade_k"] is not None and pairs[(9, 12)]["first_cascade_k"] > 1.0


def test_explicit_pairs_and_the_base_case():
    r = n2_voltage_followup(pairs=[(0, 1)], k_max=1.1)                # an arbitrary non-voltage pair: no cascade expected at base load
    assert len(r["pairs"]) == 1 and r["pairs"][0]["pair"] == (0, 1) and "chain" in r["pairs"][0]["cascade"]
