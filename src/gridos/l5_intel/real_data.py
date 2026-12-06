"""Sourced facts and regional demand profiles (Grid-India / NEA / ENTSO-E / GCCIA) with provenance.

Every number is a `Fact` with a kind:
  published  a figure in a public source (URL, retrieved 2026-11-06)
  derived    computed from published figures (formula in `note`)
  specified  a parameter fixed by the project owner (the benchmark parameter set); not measured, not verified against a datasheet or standard text by this project
  synthetic  generated here to fill what no public source gives (hourly shapes, seasonal factors, growth, noise) — anchored to the published numbers above,
             NOT a measurement and not a licensed dataset. Licensed/telemetry data (Grid-India NLDC 15-min, NEA SCADA, ENTSO-E Transparency downloads, GCCIA
             operational data) must be dropped in via `load_csv_profile` to replace the synthetic shapes.
`data/real/provenance.json` is generated from FACTS (a test keeps them in sync).
"""
from __future__ import annotations

import csv
import json
import pathlib
from dataclasses import asdict, dataclass

import numpy as np

R = "2026-11-06"


@dataclass(frozen=True)
class Fact:
    id: str
    value: object
    unit: str
    source: str
    url: str
    kind: str                  # published | derived | specified | synthetic
    note: str = ""
    retrieved: str = R


FACTS = [
    # --- India / Grid-India, CERC, CEA, POSOCO ---------------------------------------------------------------------------
    Fact("in.peak_record", 260.45, "GW", "Power Ministry via Business Standard", "https://www.business-standard.com/industry/news/india-s-peak-power-demand-hits-record-260-45-gw-as-temperatures-rise-126051901714_1.html", "published", "all-time peak, 19 May 2026, 15:40, met without shortfall (previous 257.37 GW on 18 May, 256.1 GW on 25 Apr 2026)"),
    Fact("in.peak_nonsolar", 247.21, "GW", "ETV Bharat / Power Ministry", "https://www.etvbharat.com/en/bharat/india-meets-record-peak-power-demand-of-257-dot-37-gw-without-shortfall-enn26051904481", "published", "highest non-solar-hours peak, 22:29 (18 May 2026)"),
    Fact("in.peak_winter", 245.4, "GW", "Ministry of Power via RenewableWatch", "https://renewablewatch.in/2026/04/29/india-meets-its-all-time-peak-electricity-demand-of-256-gw-mop/", "published", "FY2025-26 winter peak, 9 Jan 2026"),
    Fact("in.installed", 524, "GW", "ETV Bharat", "https://www.etvbharat.com/en/state/india-mobilises-all-power-sources-as-electricity-demand-hits-record-256-dot-1-gw-enn26042904164", "published", "total installed capacity (~215.5 GW non-conventional), April 2026"),
    Fact("in.freq_at_peak", 50.00, "Hz", "Ministry of Power via SolarQuarter", "https://solarquarter.com/2026/04/29/india-records-all-time-high-peak-power-demand-of-256-1-gw-meets-supply-without-shortage/", "published", "grid frequency at the 256.1 GW peak"),
    Fact("in.coal_ramp_iegc", 1.0, "% MCR/min", "NTPC presentation on draft IEGC; CERC tariff comments", "https://cercind.gov.in/2024/draft_reg/TTF2024/Comments/MPPGCL.pdf", "published", "IEGC 2023: coal/lignite units declare >= 1 % of MCR per minute ramp up/down"),
    Fact("in.coal_ramp_cea", (3.0, 2.0), "% MCR/min", "CEA Flexible Operation Regulations 2023 (quoted by Grid-India)", "https://cercind.gov.in/2024/draft_reg/TTF2024/Comments/Grid Controller of India Limited.pdf", "published", ">= 3 %/min between 70-100 % MCR and >= 2 %/min between 55-70 %"),
    Fact("in.coal_ramp_observed", (0.5, 0.7), "% MCR/min", "POSOCO ramp study (Powerline, July 2019)", "https://powerline.net.in/2019/07/01/reality-check/", "published", "majority of stations declare 0.5-0.7 %/min; only ~35 % of units reach 1 %/min; 500 MW+ units 0.8-1 %"),
    Fact("in.coal_min_load", 55, "% MCR", "NTPC presentation on draft IEGC", "https://cercind.gov.in/2022/draft_reg/IEGC-PPT-2022/NTPC presentation on Draft IEGC.pdf", "published", "technical minimum / minimum turndown 55 % of MCR"),
    Fact("in.coal_test_dvc", 2.0, "% MCR/min", "DVC Durgapur Unit-2 flexible-operation test (2022)", "https://informaticsjournals.com/index.php/ijprvd/article/download/32382/21902/59905", "published", "505 MW unit achieved 2 %/min ramp in both directions, stable minimum 160 MW"),
    Fact("in.line_400kv_twin_moose", {"sil_mva": 517, "thermal_mva": (990, 1093)}, "MVA", "CERC annexure XXIV (CEA loadability table)", "https://cercind.gov.in/2015/Reports/Annexure/Annexure-XXIV.pdf", "published", "400 kV ACSR Moose twin: SIL 517 MVA, thermal limit ~990-1093 MVA per circuit"),
    Fact("in.line_765kv_quad_bersimis", {"sil_mva": 2194, "thermal_mva": 4855}, "MVA", "CERC annexure XXIV", "https://cercind.gov.in/2015/Reports/Annexure/Annexure-XXIV.pdf", "published", "765 kV quad Bersimis: SIL 2194 MVA, thermal 4855 MVA"),
    Fact("in.line_400kv_htls_twin", 1516, "A", "REC PDCL RfP amendment (Wangoo-Panchkula)", "https://www.recpdcl.in/assets/data/pdf/Amendment_XVII_Shongtong_Tidong_06062024.pdf", "published", "400 kV twin HTLS ampacity 1516 A (~1050 MVA per circuit)"),
    Fact("in.relay_zones", {"z1_pct": 80, "z2_pct": 120, "z2_time_s": (0.30, 0.50), "z3_time_s": (0.8, 1.0)}, "", "ERPC/CEA distance-protection philosophy (tutorial)", "https://www.scribd.com/document/514842083/Presentation-Part-1", "published", "Z1 80 % instantaneous; Z2 120 % (or line + 50 % shortest adjacent) 0.3-0.5 s; Z3 120 % (line + longest adjacent) 0.8-1.0 s; power-swing block I2/I1 >= 0.2 3-5 s"),
    # --- Nepal / NEA --------------------------------------------------------------------------------------------------------
    Fact("np.peak_monsoon", 3248, "MW", "NEA via Spotlight Nepal", "https://www.spotlightnepal.com/2026/07/27/peak-hour-electricity-demand-reaches-3248-mw/", "published", "evening peak 27 Jul 2026; energy demand 73,629 MWh, 22,102 MWh exported"),
    Fact("np.operating_capacity", 3740, "MW", "NEA spokesperson via ETV Bharat / PTI", "https://www.etvbharat.com/en/international/nepal-plans-to-import-up-to-1100-mw-power-from-india-enn26092905020", "published", "operating generation, Sep 2026, after ~640 MW lost to floods/landslides (4,200 MW before)"),
    Fact("np.export_to_india", (600, 800), "MW", "NEA via BusinessToday / ShareSansar", "https://www.sharesansar.com/newsdetail/india-approves-up-to-654-mw-power-supply-to-nepal-for-18-hours-daily-2026-09-15", "published", "exports to India Sep 2026; India approved up to 654 MW import for 18 h/day (no supply 18:00-24:00)"),
    Fact("np.peak_dry_samples", {"2026-01-29": 2202, "2026-03-21": 2083, "2026-06-22": 2629}, "MW", "NEA daily energy update (Urja Khabar)", "https://www.urjakhabar.com/en/news/0809419795", "published", "daily peak readings shown on the site header on those dates"),
    # --- ENTSO-E ----------------------------------------------------------------------------------------------------------
    Fact("eu.ce_reference_incident", 3000, "MW", "ENTSO-E FCR dimensioning note (SO GL Art. 153)", "https://consultations.entsoe.eu/system-operations/synchronous-area-operational-agreement-policy-1-lo/supporting_documents/Article_A1_Explanatory_Note_for_FCR%20Dimensioning.pdf", "published", "Continental Europe reference incident, both directions"),
    Fact("eu.ce_freq_quality", {"standard_range_mhz": 50, "max_instantaneous_mhz": 800, "max_steady_state_mhz": 200, "restore_min": 15}, "mHz", "ENTSO-E SOGL Annex III (via Norwegian regulation annex)", "https://www.regjeringen.no/contentassets/c88c6ef0f1da4a238cb81d1fe3db0822/vedlegg-til-forslag-til-forordning.pdf", "published", "Continental Europe frequency quality parameters"),
    Fact("eu.fcr", {"full_activation_s": 30, "full_activation_dev_mhz": 200, "deadband_mhz": 10, "per_incident_min": 15}, "", "next-kraftwerke FCR / ENTSO-E SOGL", "https://www.next-kraftwerke.com/knowledge/frequency-containment-reserve-fcr", "published", "FCR: +-3000 MW, full within 30 s at +-200 mHz, 15 min per incident, +-10 mHz dead band"),
    Fact("eu.ce_power_frequency_char", 19500, "MW/Hz", "mainsfrequency.com citing ENTSO-E Operation Handbook", "https://mainsfrequency.com/frequ_info_en.htm", "published", "~15,000 MW/Hz from primary control + load self-regulation = ~19,500 MW/Hz"),
    # --- GCCIA ------------------------------------------------------------------------------------------------------------
    Fact("gcc.hvdc_btb", 1800, "MW", "GCCIA / Alstom-AREVA (T&D World)", "https://www.tdworld.com/overhead-transmission/article/20962528/multi-country-shared-energy-system-inaugurated-in-the-gulf", "published", "Al Fadhili back-to-back HVDC 1800 MW (50 Hz GCC grid <-> 60 Hz Saudi grid); phase I was 1200 MW"),
    Fact("gcc.interconnector_mw", {"KSA": 1200, "KW": 1200, "BH": 600, "QA": 750, "AE": 900, "OM": 400}, "MW", "IJEEE 2014 (GCCIA HVDC paper)", "https://www.doi.org/10.12720/IJEEE.2.3.207-213", "published", "per-country interconnector capacity (since extended: Kuwait toward 3000 MW, UAE 2400 -> 3500 MW by Q1 2027)"),
    Fact("gcc.peaks_2024", {"KSA": 72.9, "AE": 34.0, "KW": 17.64, "OM": 8.4, "QA_2023": 9.81, "BH_2023": 3.8}, "GW", "AGSI", "https://agsi.org/analysis/the-reach-of-the-gccs-booming-renewables-sector-exceeds-grasp/", "published", "national peak demands"),
    Fact("gcc.two_peaks", "two peaks and two minima per day", "", "GCCIA CEO (The Energy Year)", "https://theenergyyear.com/articles/shared-demands/", "published", "load shape qualitative fact used for the synthetic profile"),
    # --- derived ----------------------------------------------------------------------------------------------------------
    Fact("in.nonsolar_ratio", round(247.21 / 260.45, 3), "pu", "derived", "", "derived", "non-solar peak / record peak = 247.21 / 260.45"),
    Fact("in.winter_ratio", round(245.4 / 260.45, 3), "pu", "derived", "", "derived", "winter peak / record peak"),
    Fact("np.dry_ratio", round(2202 / 3248, 3), "pu", "derived", "", "derived", "Jan-2026 daily peak 2,202 MW / monsoon peak 3,248 MW"),
    # --- synthetic (declared) ---------------------------------------------------------------------------------------------
    Fact("spec.ne39_dynamics", {"H_s": "4.0-5.0 (mean 4.5) thermal/hydro, 23.3 for the large equivalent unit at bus 39", "D_pu": "0.01-0.05", "Td0p_s": "6.0-8.0", "base_mva": 100, "freq_hz": "50 (India) / 60 (US)"},
         "", "project parameter set (user)", "", "specified", "per-unit assignment inside the ranges is this project's (l1_twin/ne39.py); the loss of the 1000 MW unit also removes its 23.3 s of inertia"),
    Fact("spec.trip_settings", {"f_over": (50.5, 60.5), "f_under": (49.2, 59.2), "v_over_pu_time_s": (1.10, 0.16), "v_under_pu_time_s": (0.85, 2.0)}, "Hz / pu / s", "project parameter set (user)", "", "specified",
         "labelled IEEE 1547 in the request; 1547 is a 60 Hz DER standard, so these are used as generic generator/area trip limits; the frequency trip delay (0.2 s) is an assumption"),
    Fact("spec.opal_io", {"module": "OP5330/OP5340", "v_range_V": 10.0, "bits": 16}, "", "project parameter set (user)", "", "specified", "locked in l1_twin/hil_channelmap.PROFILES with verified=False: compare with the datasheet of the card fitted"),
    Fact("spec.emission_factors", {"grid_in_kg_per_kwh": 0.71, "renewable_kg_per_kwh": 0.0}, "kg CO2/kWh", "project parameter set (user)", "", "specified", "all-India average mix baseline; not the official CEA value of any specific year"),
    Fact("spec.user_double_peak", "off-peak 0.45-0.55 (00-05), morning 0.85-0.95 (08-11), mid-day 0.70 (12-16), evening 1.00 (18-22)", "pu of peak", "project parameter set (user)", "", "specified",
         "double-peak anchor requested for load_csv_profile. NOTE: the published 2026 India record (260.45 GW) was at 15:40, i.e. in the solar hours, so a 0.70 mid-day drop does not describe 2026 all-India net demand; "
         "keep `india` (published anchors) for studies meant to reproduce 2026 and use `india_double_peak` for the specified benchmark"),
    Fact("syn.hourly_shapes", "gaussian-bump diurnal shapes per region", "pu", "this project", "", "synthetic", "peak hours and shoulder ratios anchored to the published peaks; shapes are NOT measured"),
    Fact("syn.seasonal_factors", "monthly multipliers per region", "pu", "this project", "", "synthetic", "India/GCC/ENTSO-E from the published winter/summer peak ratios where given, otherwise assumed"),
    Fact("syn.noise_growth", "AR(1) noise sigma 1.5 %, growth 4 %/yr (India), 0 elsewhere", "", "this project", "", "synthetic", "to make a long timeline; not forecast"),
    Fact("syn.ne39_units", "unit kinds/H/tau_g/tau_t in l1_twin/ne39.py", "", "this project", "", "synthetic", "unit sizes follow the user's spec (250-1000 MW, 6200 MW); kinds and dynamics are assumptions, ramps follow the published Indian coal figures"),
    Fact("syn.ne39_ratings", "1200/1400/1600 MVA, N-1 <= 65 % of rating", "MVA", "user spec + this project", "", "synthetic", "classes from the user's 1200-1600 MVA range; assignment rule in tools/export_ne39.py"),
]

FACTS_BY_ID = {f.id: f for f in FACTS}


def write_provenance(path: str | pathlib.Path | None = None) -> pathlib.Path:
    p = pathlib.Path(path or pathlib.Path(__file__).resolve().parents[1] / "data" / "real" / "provenance.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(f) for f in FACTS], indent=1, default=list))
    return p


# ---- regional demand profiles ---------------------------------------------------------------------------------------------
# (hour, pu of peak) anchors of the specified double-peak benchmark; every window of the specification is met exactly (see `anchor_report`)
DOUBLE_PEAK_ANCHORS = [(0.0, 0.52), (2.5, 0.48), (5.0, 0.50), (6.5, 0.70), (8.0, 0.88), (9.5, 0.92), (11.0, 0.88), (12.0, 0.70), (16.0, 0.70), (17.0, 0.86), (18.0, 1.00),
                       (22.0, 1.00), (23.0, 0.75), (24.0, 0.52)]
ANCHOR_WINDOWS = {"off_peak": ((0.0, 5.0), 0.45, 0.55), "morning_peak": ((8.0, 11.0), 0.85, 0.95), "mid_day_drop": ((12.0, 16.0), 0.70, 0.70), "evening_peak": ((18.0, 22.0), 1.00, 1.00)}


def double_peak_day(step_min: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Specified benchmark: 0.5 baseline, 0.9 morning peak, 0.7 solar mid-day drop, 1.0 evening peak (cosine-smoothed between the anchors)."""
    h = np.arange(0, 24, step_min / 60.0)
    xs, ys = zip(*DOUBLE_PEAK_ANCHORS)
    y = np.empty_like(h)
    for i, t in enumerate(h):
        k = max(j for j in range(len(xs) - 1) if xs[j] <= t)
        u = (t - xs[k]) / (xs[k + 1] - xs[k])
        w = (1 - np.cos(np.pi * u)) / 2
        y[i] = ys[k] + (ys[k + 1] - ys[k]) * w
    return h, y


def anchor_report(h: np.ndarray, y: np.ndarray, tol: float = 0.0) -> dict:
    """Check a normalised (peak = 1) daily series against the double-peak windows; returns the min/max in every window and whether it is inside the specified band."""
    y = np.asarray(y, float) / np.max(y)
    out = {}
    for name, ((a, b), lo, hi) in ANCHOR_WINDOWS.items():
        m = (h >= a) & (h <= b)
        out[name] = {"min": round(float(y[m].min()), 3), "max": round(float(y[m].max()), 3), "band": (lo, hi), "ok": bool(y[m].min() >= lo - tol - 1e-9 and y[m].max() <= hi + tol + 1e-9)}
    out["all_ok"] = all(v["ok"] for v in out.values())
    return out


def anchored_profile(csv_path: str | None = None, step_min: int = 15, time_col: str = "timestamp", value_col: str = "demand_mw") -> dict:
    """The profile entry point: with a CSV (real telemetry) -> normalised series plus its deviation from the double-peak anchor; without -> the anchor itself."""
    h_a, y_a = double_peak_day(step_min)
    if csv_path is None:
        return {"source": "synthetic double-peak anchor", "hours": h_a, "pu": y_a, "anchor_report": anchor_report(h_a, y_a)}
    t, v = load_csv_profile(csv_path, time_col, value_col)
    hh = (t % 24.0) if t.max() > 24 else t
    order = np.argsort(hh)
    pu = v / v.max()
    return {"source": csv_path, "hours": hh[order], "pu": pu[order], "anchor_report": anchor_report(hh[order], pu[order], tol=0.05),
            "rms_vs_anchor": float(np.sqrt(np.mean((np.interp(hh[order], h_a, y_a) - pu[order]) ** 2)))}


def _bump(h, mu, sd):
    d = np.minimum(np.abs(h - mu), 24 - np.abs(h - mu))
    return np.exp(-(d / sd) ** 2)


def _shape(region: str, h: np.ndarray, weekend: bool = False) -> np.ndarray:
    if region == "india":                              # solar-hours peak ~15:40, non-solar shoulder ~22:00 = 0.949 of the peak, early-morning trough
        y = 0.80 + 0.19 * _bump(h, 15.7, 3.3) + 0.1345 * _bump(h, 22.0, 2.1) - 0.05 * _bump(h, 5.0, 2.0)     # 0.1345 calibrates non-solar peak / peak = 0.949 (published)
    elif region == "india_double_peak":
        y = double_peak_day(int(round(60 * (h[1] - h[0]))))[1] if len(h) > 1 else np.array([1.0])
    elif region == "nepal":                            # morning bump 08:00, evening peak 18:30-20:00
        y = 0.52 + 0.20 * _bump(h, 8.0, 2.0) + 0.48 * _bump(h, 19.0, 2.2)
    elif region == "entsoe":                           # Continental Europe: 11:00 and 19:00 peaks, night trough
        y = 0.70 + 0.27 * _bump(h, 11.0, 3.0) + 0.30 * _bump(h, 19.0, 2.4) - 0.02 * _bump(h, 4.0, 2.0)
        if weekend:
            y = 0.62 + 0.22 * _bump(h, 12.0, 3.5) + 0.25 * _bump(h, 19.0, 2.5)
    elif region == "gcc":                              # two peaks (afternoon cooling load and late evening) and two minima
        y = 0.55 + 0.45 * _bump(h, 15.5, 2.8) + 0.38 * _bump(h, 22.0, 2.3)
    else:
        raise KeyError(region)
    return y / y.max()


SEASON = {                                              # month 1..12 multipliers on the annual peak (synthetic, anchored where the published ratio exists)
    "india": [0.942, 0.95, 0.97, 1.00, 1.00, 0.98, 0.88, 0.88, 0.92, 0.92, 0.90, 0.93],               # Jan = 245.4/260.45
    "india_double_peak": [0.942, 0.95, 0.97, 1.00, 1.00, 0.98, 0.88, 0.88, 0.92, 0.92, 0.90, 0.93],
    "nepal": [0.68, 0.66, 0.64, 0.70, 0.75, 0.81, 1.00, 0.98, 0.90, 0.80, 0.75, 0.72],                 # Jan 2202, Mar 2083, Jun 2629, Jul 3248 (published) over 3248
    "entsoe": [1.00, 0.99, 0.93, 0.88, 0.85, 0.85, 0.86, 0.84, 0.88, 0.93, 0.97, 1.00],
    "gcc": [0.45, 0.46, 0.55, 0.70, 0.88, 1.00, 1.00, 1.00, 0.95, 0.75, 0.55, 0.46],
}
PEAK_MW = {"india": 260_450.0, "india_double_peak": 260_450.0, "nepal": 3248.0, "entsoe": None, "gcc": None}                             # None: no single published system peak used here
GROWTH = {"india": 0.04, "india_double_peak": 0.04, "nepal": 0.06, "entsoe": 0.0, "gcc": 0.03}


def day_profile(region: str, month: int = 6, weekend: bool = False, step_min: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """(hours, per-unit-of-annual-peak) for one day: shape x seasonal multiplier."""
    h = np.arange(0, 24, step_min / 60.0)
    return h, _shape(region, h, weekend) * SEASON[region][month - 1]


def year_profile(region: str, years: float = 1.0, step_min: int = 60, seed: int = 0, noise: float = 0.015, growth: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(t_hours, pu of the first-year annual peak) for `years` years: diurnal shape x seasonal x growth, AR(1) noise (synthetic)."""
    rng = np.random.default_rng(seed)
    per_day = int(24 * 60 / step_min)
    days = int(round(365 * years))
    out = []
    ar = 0.0
    month_len = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    for d in range(days):
        doy = d % 365
        month = int(np.searchsorted(month_len, doy, side="right")) + 1
        wk = (d % 7) in (5, 6)
        _, y = day_profile(region, month, wk, step_min)
        y = y * (1 + (GROWTH[region] if growth is None else growth)) ** (d / 365.0) * (0.96 if wk and region != "entsoe" else 1.0)
        e = rng.normal(0, noise, per_day)
        for i in range(per_day):
            ar = 0.9 * ar + e[i]
            y[i] *= 1 + ar
        out.append(y)
    y = np.concatenate(out)
    return np.arange(len(y)) * step_min / 60.0, y


def load_csv_profile(path: str, time_col: str = "timestamp", value_col: str = "demand_mw") -> tuple[np.ndarray, np.ndarray]:
    """Drop-in for licensed/real telemetry (Grid-India NLDC, NEA, ENTSO-E Transparency export, ...): two numeric columns -> (t, MW)."""
    rows = list(csv.DictReader(open(path, newline="")))
    return np.array([float(r[time_col]) for r in rows]), np.array([float(r[value_col]) for r in rows])


def profile_summary(region: str) -> dict:
    h, y = day_profile(region, 6)
    return {"region": region, "peak_hour": float(h[int(np.argmax(y))]), "min_over_peak": round(float(y.min() / y.max()), 3), "n_peaks": int(((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:]) & (y[1:-1] > 0.85 * y.max())).sum())}
