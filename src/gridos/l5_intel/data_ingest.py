"""Loaders, validators and appliers for the real data a deployment has to bring: unit tables, line ratings, relay setting sheets, telemetry, Letters of Authorisation, official
emission factors and disturbance records. Nothing here ships real data — the templates under `data/templates/` carry rows flagged EXAMPLE-SYNTHETIC, and every loader reports
`issues` (error | warning) instead of silently accepting: out-of-range values, missing columns, duplicate keys, unit mix-ups, gaps, outliers, and example rows left in by mistake.
The report's `ok` is False if there is any error; warnings (e.g. EXAMPLE source, unofficial emission factor) never block but are always listed.

  load_unit_table / apply_units            sizes, ramps, H, D, T'd0, governor lags  -> `Unit` list, Network PMAX
  load_line_ratings / apply_line_ratings   continuous / emergency / short-term MVA   -> Network RATE_A/B/C, plus `n1_headroom_report`
  load_relay_settings / audit_relay_settings  per-end zones, times, k0, POTT         -> `RelaySettings` per line end, coordination + encroachment audit with those settings
  load_telemetry                           demand series (MW/GW/kW, ISO or epoch time) -> cleaned hours/MW, gaps, outliers, daily profile vs the double-peak anchor
  load_authorisation                       host-country Letter of Authorisation (JSON/CSV) -> `Authorization`
  load_emission_factors                    country/year/value/unit/official -> kg CO2/kWh dict for the ledger
  load_disturbance / validate_disturbance  frequency record -> model validation (nadir, ROCOF, final, RMSE) and calibration (H, headroom, damping, lag)
CLI: `gridos data-check <kind> <file>`.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib
from dataclasses import dataclass, field

import numpy as np

SEV = ("error", "warning")


@dataclass
class Report:
    kind: str
    issues: list = field(default_factory=list)       # (severity, row, column, message)
    n_rows: int = 0

    def add(self, sev: str, row: int | None, col: str | None, msg: str) -> None:
        self.issues.append((sev, row, col, msg))

    @property
    def ok(self) -> bool:
        return not any(i[0] == "error" for i in self.issues)

    def summary(self) -> dict:
        return {"kind": self.kind, "rows": self.n_rows, "ok": self.ok, "errors": sum(i[0] == "error" for i in self.issues), "warnings": sum(i[0] == "warning" for i in self.issues),
                "issues": [f"{s}: row {r} {c}: {m}" for s, r, c, m in self.issues[:20]]}


def _read(path: str, rep: Report, required: list[str]) -> list[dict]:
    rows = list(csv.DictReader(open(path, newline="")))
    rep.n_rows = len(rows)
    if not rows:
        rep.add("error", None, None, "file has no data rows")
        return rows
    miss = [c for c in required if c not in rows[0]]
    if miss:
        rep.add("error", None, None, f"missing columns {miss}")
    return rows


def _num(rep: Report, row: int, r: dict, col: str, lo: float | None = None, hi: float | None = None, required: bool = True):
    v = r.get(col, "")
    if v in ("", None):
        if required:
            rep.add("error", row, col, "empty")
        return None
    try:
        x = float(v)
    except ValueError:
        rep.add("error", row, col, f"not a number: {v!r}")
        return None
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        rep.add("error", row, col, f"{x} outside [{lo}, {hi}]")
    return x


def _example_flag(rep: Report, rows: list[dict], col: str = "source") -> None:
    if any("EXAMPLE" in str(r.get(col, "")).upper() for r in rows):
        rep.add("warning", None, col, "rows flagged EXAMPLE-SYNTHETIC are template placeholders: replace them with real data before any study is quoted")


# ---- unit table ------------------------------------------------------------------------------------------------------------------------------------------------------------
UNIT_COLS = ["name", "bus", "pmax_mw", "pmin_mw", "kind", "ramp_pct_min", "h_s", "d_pu", "td0p_s", "tau_g_s", "tau_t_s", "source"]


def load_unit_table(path: str):
    from gridos.l1_twin.ne39 import Unit
    rep = Report("unit_table")
    rows = _read(path, rep, UNIT_COLS)
    units, seen = [], set()
    for i, r in enumerate(rows, 2):
        bus = int(_num(rep, i, r, "bus", 1) or 0)
        pmax = _num(rep, i, r, "pmax_mw", 1, 2000)
        pmin = _num(rep, i, r, "pmin_mw", 0)
        if pmax is not None and pmin is not None and pmin > pmax:
            rep.add("error", i, "pmin_mw", "pmin > pmax")
        if r.get("kind") not in ("coal", "gas", "hydro", "nuclear", "wind", "solar", "battery"):
            rep.add("error", i, "kind", f"unknown kind {r.get('kind')!r}")
        ramp = _num(rep, i, r, "ramp_pct_min", 0.1, 20)
        h = _num(rep, i, r, "h_s", 0.5, 30)
        d = _num(rep, i, r, "d_pu", 0, 10)
        td = _num(rep, i, r, "td0p_s", 1, 15)
        tg = _num(rep, i, r, "tau_g_s", 0.01, 5)
        tt = _num(rep, i, r, "tau_t_s", 0, 10)
        if bus in seen:
            rep.add("error", i, "bus", f"duplicate bus {bus}")
        seen.add(bus)
        if None not in (pmax, ramp, h, d, td, tg, tt):
            units.append(Unit(bus, pmax, r["kind"] if r["kind"] in ("coal", "gas", "hydro") else "gas", ramp, tg, tt, h, d, td))
    _example_flag(rep, rows)
    return units, rep


def apply_units(net, units) -> None:
    """Set Pmax of the network's generators from the table (matched by bus number, 1-based as in the table)."""
    from gridos.l1_twin.powerflow import G_BUS, PMAX
    by = {u.bus: u for u in units}
    for g in net.gen:
        u = by.get(int(g[G_BUS]) + 1)
        if u is not None:
            g[PMAX] = u.pmax


# ---- line ratings ------------------------------------------------------------------------------------------------------------------------------------------------------
RATING_COLS = ["from_bus", "to_bus", "circuit", "rate_a_mva", "rate_b_mva", "rate_c_mva", "kv", "source"]


def load_line_ratings(path: str):
    rep = Report("line_ratings")
    rows = _read(path, rep, RATING_COLS)
    out, seen = [], set()
    for i, r in enumerate(rows, 2):
        f, t = int(_num(rep, i, r, "from_bus", 1) or 0), int(_num(rep, i, r, "to_bus", 1) or 0)
        c = int(_num(rep, i, r, "circuit", 1) or 1)
        a = _num(rep, i, r, "rate_a_mva", 10, 10000)
        b = _num(rep, i, r, "rate_b_mva", 10, 12000)
        cc = _num(rep, i, r, "rate_c_mva", 10, 15000)
        kv = _num(rep, i, r, "kv", 33, 1200)
        if None not in (a, b, cc) and not (a <= b <= cc):
            rep.add("error", i, "rate_b_mva", f"ratings must satisfy A <= B <= C, got {a}, {b}, {cc}")
        key = (min(f, t), max(f, t), c)
        if key in seen:
            rep.add("error", i, "circuit", f"duplicate circuit {key}")
        seen.add(key)
        if None not in (a, b, cc, kv):
            out.append({"from": f, "to": t, "circuit": c, "a": a, "b": b, "c": cc, "kv": kv})
    _example_flag(rep, rows)
    return out, rep


def apply_line_ratings(net, ratings: list[dict]) -> dict:
    """Match by (from, to, circuit ordinal) using 1-based bus numbers; unmatched table rows and branches that keep their old rating are returned."""
    from gridos.l1_twin.powerflow import F_BUS, RATE_A, RATE_B, RATE_C, T_BUS
    bus_no = net.bus[:, 0].astype(int)
    index: dict = {}
    for k in range(net.branch.shape[0]):
        key = tuple(sorted((int(bus_no[int(net.branch[k, F_BUS])]) + 1, int(bus_no[int(net.branch[k, T_BUS])]) + 1)))
        index.setdefault(key, []).append(k)
    applied, unmatched = set(), []
    for r in ratings:
        ks = index.get((min(r["from"], r["to"]), max(r["from"], r["to"])), [])
        if r["circuit"] - 1 >= len(ks):
            unmatched.append((r["from"], r["to"], r["circuit"]))
            continue
        k = ks[r["circuit"] - 1]
        net.branch[k, RATE_A], net.branch[k, RATE_B], net.branch[k, RATE_C] = r["a"], r["b"], r["c"]
        applied.add(k)
    return {"applied": len(applied), "unmatched_rows": unmatched, "branches_without_new_rating": sorted(set(range(net.branch.shape[0])) - applied)}


def n1_headroom_report(net, limit_pct: float = 100.0) -> dict:
    """DC N-1 on the dispatch stored in the network: branches whose post-contingency flow exceeds `limit_pct` of the continuous rating, and the worst case. This is the diagnosis for
    'derived ratings leave no N-1 headroom, secure clearing sheds load'."""
    from gridos.l1_twin.powerflow import PD, PG, RATE_A
    from gridos.l3_packets.market import DCModel
    dc = DCModel(net)
    lod = dc.lodf()
    inj = np.bincount(dc.bus_of_gen, net.gen[:, PG], net.n) - net.bus[:, PD]
    flow = dc.ptdf @ inj
    post = np.abs(flow[:, None] + np.nan_to_num(lod) * flow[None, :]); np.fill_diagonal(post, 0)
    worst = np.maximum(np.abs(flow), post.max(axis=1)) / net.branch[:, RATE_A] * 100
    bad = np.where(worst > limit_pct)[0]
    return {"violating_branches": bad.tolist(), "worst_pct": round(float(worst.max()), 1), "worst_branch": int(worst.argmax()), "pct_by_branch": worst.round(1).tolist()}


# ---- relay settings --------------------------------------------------------------------------------------------------------------------------------------------------
RELAY_COLS = ["from_bus", "to_bus", "end", "z1_pct", "z1_t_s", "z2_pct", "z2_t_s", "z3_pct", "z3_t_s", "characteristic", "k0_mag", "k0_angle_deg", "pott", "source"]


def load_relay_settings(path: str):
    from gridos.l1_twin.distance_relay import RelaySettings
    rep = Report("relay_settings")
    rows = _read(path, rep, RELAY_COLS)
    out = {}
    for i, r in enumerate(rows, 2):
        f, t = int(_num(rep, i, r, "from_bus", 1) or 0), int(_num(rep, i, r, "to_bus", 1) or 0)
        end = r.get("end", "")
        if end not in ("f", "t"):
            rep.add("error", i, "end", "end must be f or t")
        z1, z2, z3 = (_num(rep, i, r, c, 10, 400) for c in ("z1_pct", "z2_pct", "z3_pct"))
        t1, t2, t3 = (_num(rep, i, r, c, 0, 10) for c in ("z1_t_s", "z2_t_s", "z3_t_s"))
        if None not in (z1, z2, z3) and not (z1 < z2 <= z3):
            rep.add("error", i, "z2_pct", f"zones must satisfy Z1 < Z2 <= Z3, got {z1}, {z2}, {z3}")
        if None not in (t1, t2, t3) and not (t1 < t2 < t3):
            rep.add("error", i, "z2_t_s", f"times must satisfy t1 < t2 < t3, got {t1}, {t2}, {t3}")
        if z1 is not None and z1 > 90:
            rep.add("warning", i, "z1_pct", "Zone 1 above 90 % risks overreach into the next line (CT/VT and line-data error)")
        if t1 is not None and t1 > 0.05:
            rep.add("warning", i, "z1_t_s", "Zone 1 is not instantaneous")
        if r.get("characteristic") not in ("mho", "quad"):
            rep.add("error", i, "characteristic", "characteristic must be mho or quad")
        k0 = _num(rep, i, r, "k0_mag", 0, 5)
        if None not in (z1, z2, t1, t2, k0) and end in ("f", "t"):
            out[(min(f, t), max(f, t), end)] = RelaySettings(z1_pct=z1, z2_pct=z2, t1_s=t1, t2_s=t2, characteristic=r["characteristic"], pott=str(r.get("pott", "")).lower() in ("1", "true", "yes"))
    _example_flag(rep, rows)
    return out, rep


def audit_relay_settings(net, table: dict) -> dict:
    """Run the coordination and encroachment checks with the *loaded* settings: Zone-2 overreach past the adjacent Zone 1 without enough time margin (CTI 0.15 s), Zone 2
    encroachment on emergency-rating load, and lines/ends with no settings at all."""
    from gridos.l1_twin.distance_relay import RelaySettings, _zline, in_zone
    from gridos.l1_twin.powerflow import BR_R, BR_X, F_BUS, RATE_B, T_BUS
    zl = np.abs(net.branch[:, BR_R] + 1j * net.branch[:, BR_X])
    bus = net.bus[:, 0].astype(int)
    key = lambda k: tuple(sorted((int(bus[int(net.branch[k, F_BUS])]) + 1, int(bus[int(net.branch[k, T_BUS])]) + 1)))
    cti = 0.15
    miss, conflicts, enc = [], [], []
    for k in range(net.branch.shape[0]):
        for end in ("f", "t"):
            s = table.get(key(k) + (end,))
            if s is None:
                miss.append((key(k), end))
                continue
            phi = np.arccos(0.9)
            zload = 0.9 ** 2 / (net.branch[k, RATE_B] / net.base_mva) * np.exp(1j * phi)
            if in_zone(zload, _zline(net, k), s.z2_pct, s):
                enc.append((key(k), end))
            near = int(net.branch[k, T_BUS]) if end == "f" else int(net.branch[k, F_BUS])
            for j in range(net.branch.shape[0]):
                if j != k and near in (int(net.branch[j, F_BUS]), int(net.branch[j, T_BUS])):
                    reach = (s.z2_pct / 100.0 - 1.0) * zl[k] / zl[j]
                    sj = table.get(key(j) + ("f" if int(net.branch[j, F_BUS]) == near else "t",))
                    if sj is not None and reach > sj.z1_pct / 100.0 and s.t2_s < sj.t2_s + cti - 1e-9:
                        conflicts.append({"relay": key(k) + (end,), "adjacent": key(j), "t2": s.t2_s, "needs_s": sj.t2_s + cti})
    return {"ends_without_settings": miss, "zone2_time_conflicts": conflicts, "zone2_load_encroachment": enc, "clean": not (conflicts or enc)}


# ---- telemetry ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def _parse_time(v: str) -> float:
    try:
        return float(v)
    except ValueError:
        return dt.datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()


def load_telemetry(path: str, time_col: str = "timestamp", value_col: str = "demand", unit_col: str = "unit", max_gap_factor: float = 2.5):
    rep = Report("telemetry")
    rows = _read(path, rep, [time_col, value_col])
    if not rows:
        return None, rep
    t, v, bad = [], [], 0
    scale = {"MW": 1.0, "GW": 1000.0, "KW": 1e-3, "W": 1e-6}
    units = set()
    for i, r in enumerate(rows, 2):
        try:
            tt, vv = _parse_time(r[time_col]), float(r[value_col])
        except (ValueError, KeyError):
            bad += 1
            continue
        u = str(r.get(unit_col, "MW")).strip().upper() or "MW"
        units.add(u)
        if u not in scale:
            rep.add("error", i, unit_col, f"unknown unit {u!r}")
            continue
        t.append(tt); v.append(vv * scale[u])
    if bad:
        rep.add("error", None, value_col, f"{bad} rows with an unparsable time or value")
    if len(units) > 1:
        rep.add("warning", None, unit_col, f"mixed units {sorted(units)} were normalised to MW — check the series is not corrupted at the switch")
    _example_flag(rep, rows)
    if len(t) < 10:
        rep.add("error", None, None, "fewer than 10 usable rows")
        return None, rep
    t, v = np.array(t), np.array(v)
    secs = t.max() > 1e6                                                       # epoch seconds vs hours
    th = (t - t[0]) / (3600.0 if secs else 1.0)
    if np.any(np.diff(th) <= 0):
        rep.add("error", None, time_col, "timestamps are not strictly increasing (duplicates or disorder)")
    step = float(np.median(np.diff(th)))
    gaps = np.where(np.diff(th) > max_gap_factor * step)[0]
    if len(gaps):
        rep.add("warning", None, time_col, f"{len(gaps)} gaps longer than {max_gap_factor} x the median step ({step * 60:.1f} min)")
    if np.any(v < 0):
        rep.add("error", None, value_col, "negative demand values")
    med = np.median(v); mad = np.median(np.abs(v - med)) + 1e-9
    out = np.where(np.abs(v - med) / (1.4826 * mad) > 8)[0]
    if len(out):
        rep.add("warning", None, value_col, f"{len(out)} outliers (robust z > 8): first at index {int(out[0])}")
    flat = int(np.max([len(list(g)) for g in np.split(np.arange(len(v)), np.where(np.diff(v) != 0)[0] + 1)]))
    if flat > max(6, len(v) // 20):
        rep.add("warning", None, value_col, f"a constant run of {flat} samples (stuck sensor / filled data)")
    return {"t_h": th, "mw": v, "step_h": step, "outlier_idx": out.tolist(), "gap_idx": gaps.tolist(), "peak_mw": float(v.max())}, rep


def profile_from_telemetry(ts: dict) -> dict:
    """Median day shape of a cleaned series, normalised to its peak, and its distance to the double-peak anchor."""
    from .real_data import anchor_report, double_peak_day
    h = (ts["t_h"] % 24.0)
    bins = np.round(h * 4).astype(int) % 96
    y = np.array([np.median(ts["mw"][bins == b]) if np.any(bins == b) else np.nan for b in range(96)])
    y = np.interp(np.arange(96), np.arange(96)[~np.isnan(y)], y[~np.isnan(y)])
    pu = y / y.max()
    hh = np.arange(96) / 4.0
    ha, ya = double_peak_day(15)
    return {"hours": hh, "pu": pu, "rms_vs_double_peak_anchor": float(np.sqrt(np.mean((pu - ya) ** 2))), "anchor_report": anchor_report(hh, pu, tol=0.05)}


# ---- Letter of Authorisation -------------------------------------------------------------------------------------------------------------------------------------------
def load_authorisation(path: str):
    from gridos.l3_packets.article6 import Authorization
    rep = Report("authorisation")
    p = pathlib.Path(path)
    d = json.loads(p.read_text()) if p.suffix == ".json" else next(csv.DictReader(open(path, newline="")))
    req = ["authorising_party", "host_country", "activity_id", "vintage_from", "vintage_to", "cap_tco2e", "authorised_uses", "letter_reference", "issue_date"]
    miss = [k for k in req if not d.get(k)]
    if miss:
        rep.add("error", None, None, f"missing fields {miss}")
        return None, rep
    hc = str(d["host_country"]).strip().upper()
    if len(hc) != 2 or not hc.isalpha():
        rep.add("error", None, "host_country", "use the ISO 3166 alpha-2 code")
    vf, vt, cap = int(d["vintage_from"]), int(d["vintage_to"]), float(d["cap_tco2e"])
    if vf > vt or vf < 2021:
        rep.add("error", None, "vintage_from", "vintage range invalid (Article 6.2 starts with 2021 outcomes)")
    if cap <= 0:
        rep.add("error", None, "cap_tco2e", "cap must be positive")
    try:
        issued = dt.date.fromisoformat(str(d["issue_date"]))
        if issued > dt.date.today():
            rep.add("error", None, "issue_date", "authorisation dated in the future")
    except ValueError:
        rep.add("error", None, "issue_date", "use an ISO date YYYY-MM-DD")
    uses = tuple(u.strip() for u in (d["authorised_uses"] if isinstance(d["authorised_uses"], list) else str(d["authorised_uses"]).split("|")))
    acq = d.get("acquirers")
    acq_t = None if not acq else tuple(a.strip().upper() for a in (acq if isinstance(acq, list) else str(acq).split("|")))
    if "EXAMPLE" in json.dumps(d).upper():
        rep.add("warning", None, None, "EXAMPLE-SYNTHETIC authorisation: no real host country has authorised anything")
    if not rep.ok:
        return None, rep
    return Authorization(str(d["activity_id"]), hc, vf, vt, cap, uses, acq_t, project_ef_kg_per_kwh=float(d.get("project_ef_kg_per_kwh", 0.0))), rep


# ---- official emission factors -----------------------------------------------------------------------------------------------------------------------------------------
EF_TO_KG_PER_KWH = {"KG/KWH": 1.0, "T/MWH": 1.0, "TCO2/MWH": 1.0, "G/KWH": 1e-3, "KG/MWH": 1e-3, "G/MWH": 1e-6}


def load_emission_factors(path: str):
    rep = Report("emission_factors")
    rows = _read(path, rep, ["country", "year", "ef", "unit", "official", "source"])
    ef: dict = {}
    for i, r in enumerate(rows, 2):
        u = str(r.get("unit", "")).strip().upper()
        if u not in EF_TO_KG_PER_KWH:
            rep.add("error", i, "unit", f"unknown unit {u!r}")
            continue
        v = _num(rep, i, r, "ef", 0) 
        if v is None:
            continue
        kg = v * EF_TO_KG_PER_KWH[u]
        if kg > 1.3:
            rep.add("error", i, "ef", f"{kg:.2f} kg/kWh is above any grid average — unit mix-up?")
        if str(r.get("official", "")).strip().lower() not in ("1", "true", "yes"):
            rep.add("warning", i, "official", f"{r['country']}: factor is not marked official")
        c, y = str(r["country"]).strip().upper(), int(float(r["year"]))
        if c not in ef or y > ef[c][0]:
            ef[c] = (y, kg)
    _example_flag(rep, rows)
    return {c: v for c, (y, v) in ef.items()}, rep


# ---- disturbance record --------------------------------------------------------------------------------------------------------------------------------------------------------
def load_disturbance(path: str):
    rep = Report("disturbance")
    rows = _read(path, rep, ["t_s", "f_hz"])
    if not rows:
        return None, rep
    t = np.array([float(r["t_s"]) for r in rows]); f = np.array([float(r["f_hz"]) for r in rows])
    if np.any(np.diff(t) <= 0):
        rep.add("error", None, "t_s", "time not strictly increasing")
    if t[-1] - t[0] < 10:
        rep.add("error", None, "t_s", "record shorter than 10 s: cannot see the nadir and the primary response")
    if np.median(np.diff(t)) > 0.5:
        rep.add("warning", None, "t_s", "sampling slower than 2 Hz: the nadir and the first-second ROCOF are under-resolved (PMU data at 10-50 Hz is what this needs)")
    if f.min() < 40 or f.max() > 70:
        rep.add("error", None, "f_hz", "frequencies outside 40-70 Hz")
    if abs(np.mean(f[:3]) - 50) > 0.3 and abs(np.mean(f[:3]) - 60) > 0.3:
        rep.add("warning", None, "f_hz", "the record does not start near 50/60 Hz: is the disturbance at its start?")
    _example_flag(rep, rows)
    loss = rows[0].get("p_lost_mw")
    return {"t": t, "f": f, "loss_mw": float(loss) if loss not in (None, "") else None}, rep


def validate_disturbance(rec: dict, params=None, loss_mw: float | None = None, calibrate: bool = True) -> dict:
    from gridos.l1_twin import freq_aggregate as FA
    p = params or FA.AggregateParams()
    loss = loss_mw if loss_mw is not None else rec["loss_mw"]
    if loss is None:
        raise ValueError("the lost MW is needed (column p_lost_mw or loss_mw=)")
    out = {"uncalibrated": FA.validate(p, rec["t"], rec["f"], loss)}
    if calibrate:
        fit = FA.fit(p, rec["t"], rec["f"], loss)
        out["calibration"] = {"params": fit["params"], "rmse_before_hz": fit["rmse_before"], "rmse_after_hz": fit["rmse_after"], "rel_std_err": fit["rel_std_err"]}
        out["calibrated"] = FA.validate(fit["params"], rec["t"], rec["f"], loss)
    return out


# ---- templates ----------------------------------------------------------------------------------------------------------------------------------------------------------------
TEMPLATES = {
    "unit_table.csv": UNIT_COLS, "line_ratings.csv": RATING_COLS, "relay_settings.csv": RELAY_COLS, "telemetry.csv": ["timestamp", "demand", "unit", "source"],
    "emission_factors.csv": ["country", "year", "ef", "unit", "official", "source"], "disturbance.csv": ["t_s", "f_hz", "p_lost_mw", "source"],
}
_EX = {"unit_table.csv": [["EX1", 1, 500, 200, "coal", 1.0, 5.0, 0.03, 7.0, 0.2, 0.5, "EXAMPLE-SYNTHETIC"]],
       "line_ratings.csv": [[1, 2, 1, 1200, 1380, 1560, 500, "EXAMPLE-SYNTHETIC"]],
       "relay_settings.csv": [[1, 2, "f", 80, 0.0, 120, 0.3, 150, 0.9, "mho", 0.65, -5, "false", "EXAMPLE-SYNTHETIC"]],
       "telemetry.csv": None,
       "emission_factors.csv": [["IN", 2024, 0.71, "kg/kWh", "false", "EXAMPLE-SYNTHETIC"]], "disturbance.csv": None}


def write_templates(directory: str) -> list[str]:
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for name, cols in TEMPLATES.items():
        rows = _EX[name]
        if rows is None and name == "telemetry.csv":                       # 3 days at 15 min from the double-peak anchor (synthetic)
            from .real_data import double_peak_day
            _, y = double_peak_day(15)
            t0 = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
            rows = [[(t0 + dt.timedelta(minutes=15 * i)).isoformat().replace("+00:00", "Z"), round(1000 * float(y[i % 96]), 1), "MW", "EXAMPLE-SYNTHETIC"] for i in range(3 * 96)]
        if rows is None and name == "disturbance.csv":                     # a 60 s synthetic loss of 1000 MW (model + noise, NOT a recorded event)
            from gridos.l1_twin.freq_aggregate import AggregateParams, synthetic_record
            tt, ff = synthetic_record(AggregateParams(), 1000.0, 60.0, seed=1)
            rows = [[round(float(a), 2), round(float(b), 4), 1000.0, "EXAMPLE-SYNTHETIC"] for a, b in zip(tt, ff)]
        with open(d / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rows)
        out.append(str(d / name))
    (d / "authorisation.json").write_text(json.dumps({"authorising_party": "EXAMPLE-SYNTHETIC national focal point", "host_country": "NP", "activity_id": "EXAMPLE-ACTIVITY", "vintage_from": 2026,
                                                       "vintage_to": 2028, "cap_tco2e": 100000, "authorised_uses": ["NDC"], "acquirers": ["IN"], "letter_reference": "EXAMPLE-SYNTHETIC",
                                                       "issue_date": "2026-01-01"}, indent=1))
    out.append(str(d / "authorisation.json"))
    return out


KINDS = {"units": load_unit_table, "ratings": load_line_ratings, "relays": load_relay_settings, "telemetry": load_telemetry, "authorisation": load_authorisation,
         "emission-factors": load_emission_factors, "disturbance": load_disturbance}


def check(kind: str, path: str) -> dict:
    _, rep = KINDS[kind](path)
    return rep.summary()
