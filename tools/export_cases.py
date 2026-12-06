"""Export IEEE test systems (MATPOWER layout) + reference AC solution from pandapower to JSON.
Dev-time only: `pip install pandapower`. The solver in gridos.l1_twin.powerflow is validated against these."""
import json, sys
import numpy as np
import pandapower as pp
import pandapower.networks as pn

CASES = {"ieee14": pn.case14, "ieee30": pn.case_ieee30, "ieee118": pn.case118, "ieee300": pn.case300}
# large MATPOWER/PEGASE cases (European TSO-derived; NOT IEEE test systems) for the sparse solver. Select with: export_cases.py OUT large
LARGE = {"pegase1354": pn.case1354pegase, "pegase2869": pn.case2869pegase, "pegase9241": pn.case9241pegase}
if len(sys.argv) > 2 and sys.argv[2] == "large":
    CASES = LARGE
out = sys.argv[1] if len(sys.argv) > 1 else "src/gridos/l1_twin/cases"
for name, fn in CASES.items():
    net = fn()
    pp.runpp(net, algorithm="nr", init="flat", max_iteration=50, tolerance_mva=1e-9, numba=False, enforce_q_lims=False)
    ppc = net._ppc
    bus, gen, br = ppc["bus"], ppc["gen"], ppc["branch"]
    data = {"name": name, "baseMVA": float(ppc["baseMVA"]),
            "bus": bus[:, :13].tolist(), "gen": gen[:, :10].tolist(), "branch": br[:, :13].tolist(),
            "ref_vm": bus[:, 7].tolist(), "ref_va_deg": bus[:, 8].tolist()}
    json.dump(data, open(f"{out}/{name}.json", "w"))
    print(name, bus.shape[0], "buses", br.shape[0], "branches", gen.shape[0], "gens")
