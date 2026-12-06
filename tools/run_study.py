#!/usr/bin/env python
"""Shardable long studies for cloud / cluster runs: `python tools/run_study.py n2-ac --shard 2/8 --workers 16 --out out/n2ac-2.json`.

Studies: n2-ac (every non-islanding branch pair of the 39-bus case, AC), ne39-cascade (all initiating events x rating cases), guard-policy (v0.7 vs v0.8, 144 contingency pairs),
risk-validation (3-year timeline). A shard takes every N-th work item, so the union of shards 1..N equals the full study; `merge` combines shard files.
"""
from __future__ import annotations

import argparse
import json
import sys


def _shard(items: list, spec: str) -> list:
    i, n = (int(x) for x in spec.split("/"))
    if not 1 <= i <= n:
        raise SystemExit("--shard i/N with 1 <= i <= N")
    return items[i - 1::n]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["n2-ac", "ne39-cascade", "guard-policy", "risk-validation", "merge"])
    p.add_argument("inputs", nargs="*", help="merge: shard files")
    p.add_argument("--shard", default="1/1")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out", default="-")
    a = p.parse_args(argv)
    if a.study == "n2-ac":
        from gridos.l1_twin import ne39
        net = ne39.load()
        m = net.branch.shape[0]
        pairs = _shard([(x, y) for x in range(m) for y in range(x + 1, m)], a.shard)
        r = ne39.n2_ac(net, workers=a.workers, pairs=pairs)
        r = {k: v for k, v in r.items() if k != "worst"} | {"shard": a.shard}
    elif a.study == "ne39-cascade":
        from gridos.sim.ne39_cascade import study
        cases = _shard([("sized", {}), ("derived", {}), ("derated", {"derate": 0.75}), ("derated", {"derate": 0.6}), ("sized", {"load_scale": 1.05}), ("sized", {"load_scale": 1.10})], a.shard)
        r = {"shard": a.shard, "results": [{k: v for k, v in study(c, **kw).items() if k != "rows"} | {"args": kw} for c, kw in cases]}
    elif a.study == "guard-policy":
        from gridos.sim.area_sweeps import guard_policy_study
        times = tuple(_shard([0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0], a.shard))
        r = {"shard": a.shard, "times": times, **guard_policy_study(times=times)}
    elif a.study == "risk-validation":
        from gridos.sim.long_timeline import validate_risk_model
        r = {"shard": a.shard, **validate_risk_model()}
    else:
        outs = [json.load(open(f)) for f in a.inputs]
        r = {"shards": len(outs), "merged": outs}
    txt = json.dumps(r, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    if a.out == "-":
        print(txt)
    else:
        open(a.out, "w").write(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
