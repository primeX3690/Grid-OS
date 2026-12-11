"""Declarative, versioned grid codes: frequency/RoCoF/UFLS limits, breaker delays and IEC/IEEE inverse-time protection curves live in YAML (``configs/gridcodes/``),
not in source. ``load`` validates strictly (unknown keys, ordering, ranges); ``check_relays`` verifies relay settings against the code (curve time limits, grading margins).

Every shipped file is marked ``verified: false`` and ILLUSTRATIVE: numbers are typical of the family of codes, not transcribed from a current edition. A utility must put its own
approved values in (the versioned ``version`` + ``reference`` fields are for that audit trail)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

KNOWN_KEYS = {"schema", "code_id", "version", "reference", "verified", "family", "f_nom_hz", "base_mva", "frequency", "breaker", "curves", "coordination_margin_s", "fault_clearing_limit_ms"}
FREQ_KEYS = {"normal_band_hz", "max_dev_hz", "ufls", "ofgs", "rocof"}


class GridCodeError(ValueError):
    pass


@dataclass(frozen=True)
class Curve:
    name: str
    family: str                      # IEC | IEEE
    a: float                         # IEC: k      IEEE: A
    b: float                         # IEC: alpha  IEEE: p
    c: float = 0.0                   # IEC: unused IEEE: B
    definite_time_s: float | None = None

    def time_s(self, multiple: float, setting: float) -> float:
        """Operating time for fault current = ``multiple`` x pickup with time-multiplier / time-dial ``setting``. inf if multiple <= 1 (no operation)."""
        if self.definite_time_s is not None:
            return self.definite_time_s if multiple > 1.0 else math.inf
        if multiple <= 1.0:
            return math.inf
        if self.family == "IEC":
            return setting * self.a / (multiple ** self.b - 1.0)                       # IEC 60255-151: t = TMS * k / ((I/Is)^alpha - 1)
        return setting * (self.a / (multiple ** self.b - 1.0) + self.c)                # IEEE C37.112: t = TD * (A / (M^p - 1) + B)


@dataclass(frozen=True)
class UflsStage:
    hz: float
    shed_pct: float
    delay_s: float


@dataclass
class GridCodeProfile:
    code_id: str
    version: str
    family: str
    f_nom_hz: float
    base_mva: float
    normal_band_hz: tuple
    max_dev_hz: float
    ufls: list
    ofgs: list
    rocof_limit_hz_s: float
    rocof_window_s: float
    breaker_operating_ms: float
    curves: dict
    coordination_margin_s: float
    fault_clearing_limit_ms: float
    verified: bool
    reference: str
    raw: dict = field(default_factory=dict, repr=False)


def _need(d: dict, k: str, where: str):
    if k not in d:
        raise GridCodeError(f"{where}: missing '{k}'")
    return d[k]


def parse(d: dict) -> GridCodeProfile:
    if not isinstance(d, dict):
        raise GridCodeError("grid code must be a mapping")
    extra = set(d) - KNOWN_KEYS
    if extra:
        raise GridCodeError(f"unknown keys {sorted(extra)}")
    if d.get("schema") != 1:
        raise GridCodeError("schema must be 1")
    fam = _need(d, "family", "code")
    if fam not in ("IEC", "IEEE"):
        raise GridCodeError("family must be IEC or IEEE")
    f0 = float(_need(d, "f_nom_hz", "code"))
    if not 40 <= f0 <= 70:
        raise GridCodeError("f_nom_hz outside 40-70")
    fr = _need(d, "frequency", "code")
    if set(fr) - FREQ_KEYS:
        raise GridCodeError(f"frequency: unknown keys {sorted(set(fr) - FREQ_KEYS)}")
    band = tuple(float(x) for x in _need(fr, "normal_band_hz", "frequency"))
    if len(band) != 2 or not band[0] < f0 < band[1]:
        raise GridCodeError("normal_band_hz must bracket f_nom_hz")
    ufls = [UflsStage(float(s["hz"]), float(s["shed_pct"]), float(s.get("delay_s", 0.15))) for s in fr.get("ufls", [])]
    for a, b in zip(ufls, ufls[1:]):
        if not a.hz > b.hz:
            raise GridCodeError("UFLS stages must be listed from the highest to the lowest threshold")
    if any(s.hz >= band[0] or s.hz <= f0 - 5 or not 0 < s.shed_pct <= 100 or s.delay_s < 0 for s in ufls):
        raise GridCodeError("UFLS stage outside (f_nom-5 Hz, lower band edge) or shed % invalid")
    if sum(s.shed_pct for s in ufls) > 100:
        raise GridCodeError("UFLS total shed > 100 %")
    ofgs = [(float(s["hz"]), float(s.get("delay_s", 0.2))) for s in fr.get("ofgs", [])]
    if any(h <= band[1] for h, _ in ofgs):
        raise GridCodeError("over-frequency trip must be above the normal band")
    rc = fr.get("rocof", {})
    curves = {}
    for name, c in (d.get("curves") or {}).items():
        if "definite_time_s" in c:
            curves[name] = Curve(name, c.get("family", fam), 0.0, 0.0, 0.0, float(c["definite_time_s"]))
        elif c.get("family", fam) == "IEC":
            curves[name] = Curve(name, "IEC", float(c["k"]), float(c["alpha"]))
        else:
            curves[name] = Curve(name, "IEEE", float(c["A"]), float(c["p"]), float(c["B"]))
        if curves[name].definite_time_s is None and curves[name].b <= 0:
            raise GridCodeError(f"curve {name}: exponent must be > 0")
    br = d.get("breaker", {})
    return GridCodeProfile(d["code_id"], str(d.get("version", "")), fam, f0, float(d.get("base_mva", 100.0)), band, float(fr.get("max_dev_hz", 0.5)), ufls, ofgs,
                           float(rc.get("limit_hz_s", 1.0)), float(rc.get("window_s", 0.5)), float(br.get("operating_time_ms", 60.0)), curves,
                           float(d.get("coordination_margin_s", 0.3)), float(d.get("fault_clearing_limit_ms", 1000.0)), bool(d.get("verified", False)), str(d.get("reference", "")), d)


def load(path: str) -> GridCodeProfile:
    import yaml
    with open(path, encoding="utf-8") as f:
        return parse(yaml.safe_load(f))


def check_relays(gc: GridCodeProfile, relays: list, faults: dict) -> dict:
    """relays: [{name, curve, pickup_a, setting, breaker_ms?, backup_for?: name}]. faults: {relay_name: max fault current (A) seen at that relay's zone end}.
    Checks (1) every relay operates on its own max fault within ``fault_clearing_limit_ms``; (2) each backup relay is slower than the relay it backs up by the grading margin
    for that relay's fault current (both see the same through-fault); (3) the curve exists in the code. Returns {ok, findings, rows}."""
    rows, findings = [], []
    by = {r["name"]: r for r in relays}

    def t_of(r, i):
        c = gc.curves.get(r["curve"])
        if c is None:
            findings.append(f"{r['name']}: curve {r['curve']!r} not defined in {gc.code_id}")
            return math.inf
        return c.time_s(i / r["pickup_a"], r["setting"])

    for r in relays:
        i = faults.get(r["name"])
        if i is None:
            findings.append(f"{r['name']}: no fault current supplied")
            continue
        t = t_of(r, i)
        total = t * 1000.0 + r.get("breaker_ms", gc.breaker_operating_ms)
        rows.append({"relay": r["name"], "fault_a": i, "operate_s": t, "clear_ms": total})
        if not math.isfinite(t):
            findings.append(f"{r['name']}: does not pick up for {i:.0f} A (pickup {r['pickup_a']:.0f} A)")
        elif total > gc.fault_clearing_limit_ms:
            findings.append(f"{r['name']}: clearing {total:.0f} ms exceeds the code limit {gc.fault_clearing_limit_ms:.0f} ms")
    for r in relays:
        dn = by.get(r.get("backup_for", ""))
        if r.get("backup_for") and dn is None:
            findings.append(f"{r['name']}: backup_for {r['backup_for']!r} unknown")
        if dn is not None and dn["name"] in faults:
            i = faults[dn["name"]]
            margin = t_of(r, i) - (t_of(dn, i) + dn.get("breaker_ms", gc.breaker_operating_ms) / 1000.0)
            rows.append({"pair": f"{dn['name']} -> {r['name']}", "fault_a": i, "margin_s": margin})
            if margin < gc.coordination_margin_s:
                findings.append(f"{r['name']} backs up {dn['name']} with only {margin:.3f} s margin at {i:.0f} A (need >= {gc.coordination_margin_s:.2f} s)")
    return {"ok": not findings, "findings": findings, "rows": rows}


def ufls_check(gc: GridCodeProfile, configured: list) -> list:
    """Compare configured UFLS stages [(hz, shed_pct)] with the code: every code stage must exist at its threshold (+-20 mHz) with at least the required shed."""
    out = []
    for s in gc.ufls:
        m = [c for c in configured if abs(c[0] - s.hz) <= 0.02]
        if not m:
            out.append(f"UFLS stage {s.hz} Hz ({s.shed_pct} %) missing")
        elif max(c[1] for c in m) + 1e-9 < s.shed_pct:
            out.append(f"UFLS stage {s.hz} Hz sheds {max(c[1] for c in m)} % < required {s.shed_pct} %")
    return out
