"""Build the 39-bus New England system used as the GRID-OS reference EHV grid (dev-time; needs pandapower).
Standard IEEE-39 / MATPOWER case39 topology and impedances (34 lines + 12 transformers, 10 generators; trunk 1-2: R=0.0035 X=0.0411 B=0.6987 pu on 100 MVA)
with the project's own ratings and unit data on top (see docs/DATA_V08.md): unit sizes 250-1000 MW summing to 6200 MW, slack = the 1000 MW unit at bus 39,
peak demand 5900 MW (the standard case's 6254 MW exceeds 6200 MW of capacity), 1200/1400/1600 MVA circuit ratings sized for N-1.
Usage: python tools/export_ne39.py src/gridos/l1_twin/cases"""
import json
import sys

import numpy as np
import pandapower as pp
import pandapower.networks as pn

out = sys.argv[1] if len(sys.argv) > 1 else "src/gridos/l1_twin/cases"
net = pn.case39()
pp.runpp(net, algorithm="nr", init="flat", max_iteration=50, tolerance_mva=1e-9, numba=False, enforce_q_lims=False)
ppc = net._ppc
bus, gen, br = ppc["bus"].copy(), ppc["gen"].copy(), ppc["branch"].copy()
PEAK_MW, CAP = 5900.0, 6200.0
PMAX = {30: 250.0, 31: 540.0, 32: 650.0, 33: 630.0, 34: 510.0, 35: 650.0, 36: 560.0, 37: 540.0, 38: 870.0, 39: 1000.0}     # bus number (1-based) -> MW; sum 6200
assert abs(sum(PMAX.values()) - CAP) < 1e-9
k = PEAK_MW / bus[:, 2].sum()
bus[:, 2] *= k; bus[:, 3] *= k                                                                                           # PD, QD
bus[:, 1] = np.where(bus[:, 1] == 3, 2, bus[:, 1])
bus[38, 1] = 3                                                                                                          # slack = bus 39 (index 38)
order = np.argsort(gen[:, 0])
gen = gen[order]
for row in gen:
    b1 = int(row[0]) + 1
    row[8] = PMAX[b1]
    row[9] = 0.0
    row[1] = PMAX[b1] * PEAK_MW / CAP                                                                                   # proportional peak dispatch
    row[3], row[4] = 0.75 * PMAX[b1], -0.4 * PMAX[b1]
# ---- ratings sized for N-1 ----------------------------------------------------------------------------------------
# DC N-1 on the peak dispatch; rating class = smallest of 1200/1400/1600 MVA with N-1 flow <= 65 % of the continuous rating (headroom for N-2, reactive flow,
# ambient). Generator step-up transformers also carry >= 1.05 x unit MW / 0.9 pf. Emergency (4 h) = 1.15 x, short-term (15 min) = 1.30 x continuous.
sys.path.insert(0, "src")
from gridos.l1_twin.powerflow import Network
from gridos.l3_packets.market import DCModel
tmp = Network.from_json("newengland39") if False else None
import tempfile, os
tmpd = tempfile.mkdtemp()
json.dump({"name": "x", "baseMVA": 100.0, "bus": bus[:, :13].tolist(), "gen": gen[:, :10].tolist(), "branch": br[:, :13].tolist(), "ref_vm": bus[:, 7].tolist(), "ref_va_deg": bus[:, 8].tolist()},
          open(os.path.join(tmpd, "x.json"), "w"))
net0 = Network.from_json(os.path.join(tmpd, "x.json"))
dc = DCModel(net0)
lod = dc.lodf()
inj = np.bincount(dc.bus_of_gen, gen[:, 1], net0.n) - bus[:, 2]
flow = dc.ptdf @ inj
post = np.abs(flow[:, None] + np.nan_to_num(lod) * flow[None, :]); np.fill_diagonal(post, 0)
n1 = np.maximum(np.abs(flow), post.max(axis=1)) * 1.08                     # +8 %: reactive flow on top of the DC MW
gen_bus = {int(r[0]): r[8] for r in gen}
CLASSES = np.array([1200.0, 1400.0, 1600.0])
kinds = []
for k in range(len(br)):
    f, t = int(br[k, 0]), int(br[k, 1])
    tr = abs(br[k, 8] - 1.0) > 1e-9 or {f, t} == {22, 35}                    # 11 off-nominal taps + the 23-36 step-up (tap 1.0) = 12 transformers
    need = n1[k] / 0.65
    for b in (f, t):
        if b in gen_bus and tr:
            need = max(need, 1.05 * gen_bus[b] / 0.9)
    rating = float(CLASSES[np.searchsorted(CLASSES, need - 1e-9).clip(0, 2)])
    br[k, 5], br[k, 6], br[k, 7] = rating, 1.15 * rating, 1.30 * rating
    kinds.append("transformer" if tr else "line")
# bus ids in the case are 1-based labels in column 0 already (ppc uses 0..38 internally); keep the pandapower index so gen/branch refs stay consistent
data = {"name": "newengland39", "baseMVA": 100.0, "bus": bus[:, :13].tolist(), "gen": gen[:, :10].tolist(), "branch": br[:, :13].tolist(),
        "ref_vm": bus[:, 7].tolist(), "ref_va_deg": bus[:, 8].tolist()}
data["branch_kind"] = kinds
json.dump(data, open(f"{out}/newengland39.json", "w"))
print("buses", len(bus), "branches", len(br), "transformers", kinds.count("transformer"), "lines", kinds.count("line"), "ratings", {int(c): int((br[:, 5] == c).sum()) for c in CLASSES}, "gens", len(gen),
      "load MW", round(bus[:, 2].sum(), 1), "capacity", gen[:, 8].sum())
