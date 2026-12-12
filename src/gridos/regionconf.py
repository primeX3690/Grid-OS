"""Region toggle: one ``REGION`` switch in ``configs/region.yaml`` selects the system frequency, the grid code and the regional feature set.

    REGION: USA   ->  60 Hz, US grid code (illustrative), dynamic line rating, data-centre peak shaving, wildfire shut-off, OCPP charging
    REGION: EU    ->  50 Hz, ENTSO-E code, curtailment optimiser, firm/non-firm connections, NIS2/GDPR checks
    REGION: INDIA / GCC / NEPAL -> see ``PRESETS``

What a flag does: it decides which regional modules are IMPORTED (lazily, so a disabled module costs no start-up time or memory) and which scenarios the master demo runs.
The core engine (power flow, swing dynamics, protection, ledger) is the same for every region; no per-country copy of the code exists.
A flag can be overridden per feature in the same file (``features: {dlr: false}``) and the file is checked: unknown regions/features, or a frequency that does not match the region, are errors listed together.

The US grid code and demand profile here are ILLUSTRATIVE (``verified: False``): fill them from the NERC / regional-entity documents before using any compliance verdict.
"""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

EditionName = Literal["FACTORY_CAMPUS", "DATACENTER_TIER4", "SOLAR_WIND_IPP", "POWER_GEN_IPP", "DISCOM_UTILITY", "ENTERPRISE_FULL"]
CUSTOMER_EDITIONS = ("FACTORY_CAMPUS", "DATACENTER_TIER4", "SOLAR_WIND_IPP", "POWER_GEN_IPP", "DISCOM_UTILITY", "ENTERPRISE_FULL")


@dataclass(frozen=True)
class EditionProfile:
    name: str
    workflows: tuple[str, ...]
    full_workbench: bool = False


EDITION_PROFILES = {
    "FACTORY_CAMPUS": EditionProfile("FACTORY_CAMPUS", ("md_guard", "industrial_tariff", "mfm_opcua", "savings_report")),
    "DATACENTER_TIER4": EditionProfile("DATACENTER_TIER4", ("dc_transfer", "dc_sync", "cooling_coupling", "bacnet_bms")),
    "POWER_GEN_IPP": EditionProfile("POWER_GEN_IPP", ("cerc_dsm", "genco_ramp", "genco_bess", "genco_protocols", "sunspec")),
    "SOLAR_WIND_IPP": EditionProfile("SOLAR_WIND_IPP", ("cerc_dsm", "renewable_ramp", "genco_bess", "sunspec", "ocpp_ev", "ieee2030_5")),
    "DISCOM_UTILITY": EditionProfile("DISCOM_UTILITY", ("atc_theft", "dtr_health", "vvo_cvr", "cascade_guard", "utility_protocols", "dlms_meter")),
    "ENTERPRISE_FULL": EditionProfile("ENTERPRISE_FULL", (), full_workbench=True),
}


class RegionConfigError(ValueError):
    pass


# feature -> (modules imported when it is on, scenarios the demo runs for it, one-line meaning)
FEATURES: dict[str, tuple[tuple[str, ...], tuple[str, ...], str]] = {
    "dlr":                    (("gridos.l1_twin.dlr",), ("thermal-routing",), "dynamic line rating (IEEE 738) instead of a static ampacity"),
    "datacenter_peak_shaving": (("gridos.datacenter.demand_response",), ("dc-demand-response",), "AI data-centre demand response: deferrable compute, battery, gensets"),
    "datacenter_pulse":       (("gridos.datacenter.pulse",), ("dc-pulse", "dc-firming"), "AI training pulse-load smoothing"),
    "curtailment_optimizer":  (("gridos.l3_packets.curtailment_opt",), ("curtailment-negative-price",), "negative-price curtailment LP (export / battery / electrolyser / curtail)"),
    "flex_connection":        (("gridos.l3_packets.flex_connection",), ("flex-connection",), "firm vs non-firm grid connections"),
    "wildfire_psps":          (("gridos.l4_ai.wildfire_psps",), ("wildfire-psps",), "public-safety power shut-off planning"),
    "ocpp_charging":          (("gridos.l1_twin.ocpp", "gridos.l1_twin.ocpp201"), ("ocpp-smart-charging", "ocpp201-iso15118"), "EV smart-charging profiles"),
    "compliance_checks":      (("gridos.l5_intel.regional_compliance",), ("regional-compliance",), "NIS2 / GDPR / NERC CIP self-check"),
    "vpp_derms":              (("gridos.l4_ai.derms_vpp",), ("vpp-derms",), "virtual power plant / DERMS envelope dispatch"),
    "atc_loss":               (("gridos.l5_intel.atc_loss",), ("atc-loss",), "India AT&C loss accounting"),
    "cerc_dsm":               (("gridos.l5_intel.cerc_dsm",), ("cerc-dsm",), "CERC deviation settlement charges"),
    "refinery_islanding":     (("gridos.l4_ai.refinery_islanding", "gridos.l4_ai.refinery_dynamic"), ("refinery-islanding", "refinery-dynamic"), "captive refinery island survival"),
    "transformer_thermal":    (("gridos.l1_twin.transformer_thermal",), ("transformer-thermal",), "IEC 60076-7 transformer hot-spot and ageing"),
    "desalination":           (("gridos.l4_ai.water_energy",), ("desalination",), "desalination / cooling load scheduling"),
    "hvdc_cross_border":      (("gridos.l1_twin.hvdc",), ("hvdc", "cross-border"), "HVDC support and cross-border routing"),
}

_COMMON_OFF = {k: False for k in FEATURES}


def _preset(**on: bool) -> dict:
    return {**_COMMON_OFF, **{k: True for k, v in on.items() if v}}


@dataclass(frozen=True)
class Preset:
    f_nom: float
    grid_code: str
    demand_profile: str
    features: dict
    note: str = ""
    currency: str = "USD"
    tariff: str = "USA"            # key into tariffs.ILLUSTRATIVE_PLANS (placeholder plan: replace with the real tariff)


PRESETS: dict[str, Preset] = {
    "USA": Preset(60.0, "US-60HZ", "US", _preset(dlr=1, datacenter_peak_shaving=1, datacenter_pulse=1, wildfire_psps=1, ocpp_charging=1, compliance_checks=1, vpp_derms=1, transformer_thermal=1),
                  "60 Hz, DLR, data-centre peak shaving, wildfire shut-off; NERC CIP self-check", currency="USD", tariff="USA"),
    "EU": Preset(50.0, "EU-SOGL", "EU", _preset(curtailment_optimizer=1, flex_connection=1, ocpp_charging=1, compliance_checks=1, vpp_derms=1, hvdc_cross_border=1, datacenter_peak_shaving=1),
                 "50 Hz, curtailment optimiser, firm/non-firm connections, NIS2/GDPR", currency="EUR", tariff="EU"),
    "INDIA": Preset(50.0, "IN-IEGC", "IN", _preset(atc_loss=1, cerc_dsm=1, refinery_islanding=1, transformer_thermal=1, dlr=1, vpp_derms=1, curtailment_optimizer=1),
                    "50 Hz, AT&C loss, CERC DSM, refinery island", currency="INR", tariff="INDIA"),
    "GCC": Preset(50.0, "ME-GCC", "ME", _preset(dlr=1, transformer_thermal=1, desalination=1, refinery_islanding=1, datacenter_peak_shaving=1, ocpp_charging=1, compliance_checks=1),
                  "50 Hz, hot-climate thermal limits, desalination, refinery island", currency="AED", tariff="UAE"),
    "NEPAL": Preset(50.0, "NP-NEA", "NP", _preset(hvdc_cross_border=1, transformer_thermal=1, atc_loss=1), "50 Hz, hydro-export, cross-border", currency="NPR", tariff="NEPAL"),
    "KSA": Preset(60.0, "SA-60HZ", "KSA", _preset(dlr=1, transformer_thermal=1, desalination=1, refinery_islanding=1, datacenter_peak_shaving=1),
                  "Saudi 60 Hz regions", currency="SAR", tariff="KSA"),
}
ALIASES = {"US": "USA", "UNITED STATES": "USA", "EUROPE": "EU", "IN": "INDIA", "BHARAT": "INDIA", "ME": "GCC", "NP": "NEPAL", "SA": "KSA",
           "US_NA": "USA", "EU_ENTSOE": "EU", "MENA_GCC": "GCC", "MENA_GCC_60": "KSA", "IN_ASIA_AFRICA": "INDIA"}


@dataclass(frozen=True)
class RegionConfig:
    region: str
    f_nom: float
    grid_code: str
    demand_profile: str
    features: dict = field(default_factory=dict)
    note: str = ""
    currency: str = "USD"
    tariff: str = "USA"
    edition: str | None = None

    @property
    def enabled(self) -> list:
        return sorted(k for k, v in self.features.items() if v)

    def scenarios(self) -> list:
        out: list = []
        for f in self.enabled:
            for s in FEATURES[f][1]:
                if s not in out:
                    out.append(s)
        return out


def build(region: str, overrides: dict | None = None, freq_hz: float | None = None, *, edition: str | None = None) -> RegionConfig:
    key = ALIASES.get(str(region).strip().upper(), str(region).strip().upper())
    errs: list = []
    if key not in PRESETS:
        raise RegionConfigError(f"REGION {region!r} unknown; choose one of {sorted(PRESETS)} (aliases {sorted(ALIASES)})")
    p = PRESETS[key]
    feats = dict(p.features)
    for k, v in (overrides or {}).items():
        if k not in FEATURES:
            errs.append(f"unknown feature {k!r} (known: {sorted(FEATURES)})")
        elif not isinstance(v, bool):
            errs.append(f"feature {k!r} must be true or false, got {v!r}")
        else:
            feats[k] = v
    if freq_hz is not None and float(freq_hz) != p.f_nom:
        errs.append(f"freq_hz {freq_hz} does not match REGION {key} ({p.f_nom:g} Hz); remove freq_hz or change REGION")
    if edition is not None and edition not in CUSTOMER_EDITIONS:
        errs.append(f"unknown edition {edition!r}; choose one of {CUSTOMER_EDITIONS}")
    if errs:
        raise RegionConfigError("; ".join(errs))
    return RegionConfig(key, p.f_nom, p.grid_code, p.demand_profile, feats, p.note, p.currency, p.tariff, edition)


# ------------------------------------------------------------------ file loading (YAML; a tiny fallback parser keeps it working without PyYAML)
def _mini_yaml(text: str) -> dict:
    """Subset: ``key: value`` lines, one level of nested mapping by indentation, ``#`` comments, true/false/numbers/strings."""
    def val(s: str):
        s = s.strip().strip('"').strip("'")
        if s.lower() in ("true", "yes", "on"):
            return True
        if s.lower() in ("false", "no", "off"):
            return False
        try:
            return float(s) if "." in s else int(s)
        except ValueError:
            return s
    out: dict = {}
    cur = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if ":" not in line:
            raise RegionConfigError(f"cannot parse line: {raw!r}")
        k, _, v = line.strip().partition(":")
        if line[0] in " \t":
            if cur is None:
                raise RegionConfigError(f"indented line without a parent: {raw!r}")
            out[cur][k.strip()] = val(v)
        elif v.strip() == "":
            out[k.strip()] = {}; cur = k.strip()
        else:
            out[k.strip()] = val(v); cur = None
    return out


def load_region_config(path: str | Path | None = None, region: str | None = None) -> RegionConfig:
    """``path`` None -> ``configs/region.yaml`` next to the project. ``region`` (or env ``GRIDOS_REGION``) overrides the file, so a dashboard switch needs no file edit."""
    import os
    p = Path(path) if path else Path(__file__).resolve().parents[2] / "configs" / "region.yaml"
    raw: dict = {}
    if p.exists():
        text = p.read_text(encoding="utf-8")
        try:
            import yaml
            raw = yaml.safe_load(text) or {}
        except ImportError:
            raw = _mini_yaml(text)
        except Exception as e:
            raise RegionConfigError(f"{p}: {e}")
    elif path:
        raise RegionConfigError(f"{p} not found")
    if not isinstance(raw, dict):
        raise RegionConfigError(f"{p}: top level must be a mapping")
    allowed = {"REGION", "freq_hz", "features", "base_mva", "grid_code_file", "EDITION"}
    extra = set(raw) - allowed
    if extra:
        raise RegionConfigError(f"{p}: unknown keys {sorted(extra)} (allowed: {sorted(allowed)})")
    reg = region or os.environ.get("GRIDOS_REGION") or raw.get("REGION") or "INDIA"
    _EXTRAS.clear()
    _EXTRAS.update({k: raw[k] for k in ("base_mva", "grid_code_file") if k in raw})
    return build(reg, raw.get("features") or {}, raw.get("freq_hz"), edition=os.environ.get("GRIDOS_EDITION") or raw.get("EDITION"))


_EXTRAS: dict = {}


def region_extras() -> dict:
    """Optional keys of the last loaded region file (base_mva, grid_code_file)."""
    return dict(_EXTRAS)


# ------------------------------------------------------------------ activation
US_GRID_CODE = dict(code_id="US-60HZ", region="USA", f_nom=60.0, normal_band_hz=(59.95, 60.05), max_dev_hz=0.5, rocof_limit_hz_s=1.0, ufls_first_stage_hz=59.3,
                    reference="ILLUSTRATIVE 60 Hz values (first UFLS step 59.3 Hz is common regional practice): replace from the applicable NERC / regional-entity standard", verified=False)


def activate(cfg: RegionConfig) -> dict:
    """Register the region's grid code and import the enabled modules. Returns what was loaded and how long each import took (disabled modules are not imported)."""
    from gridos.l5_intel.compliance import GRID_CODES, GridCode
    if cfg.grid_code not in GRID_CODES and cfg.grid_code == "US-60HZ":
        d = US_GRID_CODE
        GRID_CODES[d["code_id"]] = GridCode(d["code_id"], d["region"], d["f_nom"], tuple(d["normal_band_hz"]), d["max_dev_hz"], d["rocof_limit_hz_s"], d["ufls_first_stage_hz"], d["reference"], d["verified"])
    if cfg.grid_code not in GRID_CODES:
        raise RegionConfigError(f"grid code {cfg.grid_code} is not registered")
    code = GRID_CODES[cfg.grid_code]
    if code.f_nom != cfg.f_nom:
        raise RegionConfigError(f"grid code {cfg.grid_code} is {code.f_nom} Hz but the region is {cfg.f_nom} Hz")
    from . import nominal
    nominal.set_active(cfg.f_nom, float(region_extras().get("base_mva", nominal.DEFAULT_BASE_MVA)))
    loaded, timing = [], {}
    for f in cfg.enabled:
        for m in FEATURES[f][0]:
            if m in loaded:
                continue
            t0 = time.perf_counter(); importlib.import_module(m); timing[m] = round((time.perf_counter() - t0) * 1e3, 2); loaded.append(m)
    return {"region": cfg.region, "f_nom": cfg.f_nom, "grid_code": cfg.grid_code, "grid_code_verified": code.verified, "modules_loaded": loaded, "import_ms": timing,
            "currency": cfg.currency, "tariff_plan": cfg.tariff + " (illustrative placeholder)", "features_on": cfg.enabled, "features_off": sorted(set(FEATURES) - set(cfg.enabled)), "scenarios": cfg.scenarios()}
