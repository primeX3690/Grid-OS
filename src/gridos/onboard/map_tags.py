from __future__ import annotations

from gridos.l1_twin.pal import Quality
from gridos.l1_twin.tagmap import TagMap

from .profile import CountryProfile
from .tables import read_table


def run(p: CountryProfile) -> dict:
    """Validate the declarative tag map and, if a register capture is supplied, decode it and report INVALID/out-of-range rates per tag."""
    rep = {"step": "map-tags", "errors": [], "warnings": [], "tags": 0, "capture": None}
    path = p.get("tag_map")
    if not path:
        rep["errors"].append("profile has no tag_map")
        return rep
    try:
        tm = TagMap.from_file(p.path(path))
    except Exception as e:
        rep["errors"].append(f"cannot load tag map: {e}")
        return rep
    rep["tags"] = len(tm.tags)
    rep["errors"] += tm.validate()
    want = p.get("canonical_points")
    if want:
        have = {t.canonical for t in tm.tags}
        rep["errors"] += [f"required canonical point {c} has no mapping" for c in want if c not in have]
        rep["warnings"] += [f"mapped point {c} is not in canonical_points" for c in sorted(have - set(want))]
    cap = p.get("sample_registers_csv")
    if cap and not rep["errors"]:
        t = read_table(p.path(cap))
        need = {"ts", "space", "address", "value"}
        if not need <= set(t):
            rep["errors"].append(f"capture CSV needs columns {sorted(need)}")
            return rep
        by_ts: dict = {}
        for ts, sp, ad, v in zip(t["ts"], t["space"], t["address"], t["value"]):
            by_ts.setdefault(float(ts), {})[(str(sp), int(ad))] = int(v)
        bad: dict = {}
        n = 0
        for ts, regs in sorted(by_ts.items()):
            n += 1
            for s in tm.decode(regs, ts):
                if s.quality is not Quality.GOOD:
                    bad[s.point] = bad.get(s.point, 0) + 1
        rep["capture"] = {"snapshots": n, "invalid_by_point": bad}
        for pt, k in bad.items():
            rep["errors" if k == n else "warnings"].append(f"{pt}: {k}/{n} snapshots INVALID" + (" (never decodes - wrong address/type?)" if k == n else ""))
    rep["ok"] = not rep["errors"]
    return rep
