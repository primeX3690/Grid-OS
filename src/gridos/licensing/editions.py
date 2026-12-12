"""Edition -> module catalogue and route -> module table. Pure data: change a buyer's scope by issuing a different token, never by editing code."""
from __future__ import annotations

CORE = "core"

MODULES_BY_EDITION = {
    "DISCOM_UTILITY": ("dlms_meter", "atc_theft", "dtr_health", "vvo_cvr", "flisr", "cerc_dsm", "cascade_guard", "utility_protocols"),
    "TRANSMISSION_ISO": ("dlr", "pmu_wams", "cascade_guard", "acopf", "hvdc_multiarea", "black_start"),
    "DATACENTER_MICROGRID": ("dc_transfer", "peak_shaving", "demand_response", "cooling_coupling", "islanding"),
    "RENEWABLE_EV_VPP": ("derms_vpp", "ieee2030_5", "sunspec", "ocpp_ev", "curtailment_market"),
    "FACTORY_CAMPUS": ("md_guard", "industrial_tariff", "mfm_opcua", "savings_report"),
    "DATACENTER_TIER4": ("dc_transfer", "dc_sync", "cooling_coupling", "bacnet_bms", "peak_shaving"),
    "POWER_GEN_IPP": ("cerc_dsm", "genco_ramp", "genco_bess", "genco_protocols", "sunspec"),
    "SOLAR_WIND_IPP": ("cerc_dsm", "renewable_ramp", "genco_bess", "sunspec", "ocpp_ev", "ieee2030_5"),
}
ALL_MODULES = tuple(dict.fromkeys(m for ms in MODULES_BY_EDITION.values() for m in ms))
MODULES_BY_EDITION["ENTERPRISE_FULL"] = ALL_MODULES
EDITIONS = tuple(MODULES_BY_EDITION)

# (path prefix, module). Longest prefix wins. Anything not listed (health, login, regions, simulate, powerflow, license, ...) is CORE.
ROUTE_MODULES = (
    ("/api/v4/dlr", "dlr"), ("/api/v4/pmu", "pmu_wams"), ("/api/v4/cascade", "cascade_guard"), ("/api/v4/acopf", "acopf"),
    ("/api/v4/hvdc", "hvdc_multiarea"), ("/api/v4/blackstart", "black_start"),
    ("/api/v4/dlms", "dlms_meter"), ("/api/v4/atc", "atc_theft"), ("/api/v4/dtr", "dtr_health"), ("/api/v4/vvo", "vvo_cvr"),
    ("/api/v4/flisr", "flisr"), ("/api/v4/dsm", "cerc_dsm"),
    ("/api/v4/datacenter", "dc_transfer"), ("/api/v4/peak-shaving", "peak_shaving"), ("/api/v4/demand-response", "demand_response"),
    ("/api/v4/cooling", "cooling_coupling"), ("/api/v4/islanding", "islanding"),
    ("/api/v4/vpp", "derms_vpp"), ("/api/v4/ieee2030-5", "ieee2030_5"), ("/api/v4/sunspec", "sunspec"), ("/api/v4/ev", "ocpp_ev"),
    ("/api/v4/curtailment", "curtailment_market"),
    ("/api/v4/factory/demand", "md_guard"), ("/api/v4/factory/tariff", "industrial_tariff"),
    ("/api/v4/factory/metering", "mfm_opcua"), ("/api/v4/factory/backtest", "savings_report"),
    ("/api/v4/dg-sync", "dc_sync"), ("/api/v4/bacnet", "bacnet_bms"),
    ("/api/v4/genco/ramp", "genco_ramp"), ("/api/v4/genco/bess", "genco_bess"),
    ("/api/v4/genco/protocols", "genco_protocols"), ("/api/v4/utility/protocols", "utility_protocols"),
    ("/api/v4/renewables/ramp", "renewable_ramp"),
    # legacy v0.x demo endpoints that belong to a module
    ("/traces/cascade", "cascade_guard"), ("/traces/guard", "cascade_guard"), ("/traces/black-start", "black_start"),
    ("/traces/hvdc", "hvdc_multiarea"), ("/traces/voltage-hvdc", "hvdc_multiarea"), ("/traces/cross-border", "curtailment_market"),
)


def modules_for(edition: str, extra=(), removed=()) -> frozenset:
    if edition not in MODULES_BY_EDITION:
        raise ValueError(f"unknown edition {edition!r}")
    bad = [m for m in (*extra, *removed) if m not in ALL_MODULES]
    if bad:
        raise ValueError(f"unknown module(s) {bad}")
    return frozenset((set(MODULES_BY_EDITION[edition]) | set(extra)) - set(removed))


def module_for_path(path: str) -> str:
    best, mod = -1, CORE
    for prefix, m in ROUTE_MODULES:
        if (path == prefix or path.startswith(prefix + "/")) and len(prefix) > best:
            best, mod = len(prefix), m
    return mod
