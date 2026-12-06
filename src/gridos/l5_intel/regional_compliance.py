"""Layer 5 - regional deployment self-check: data localisation, GDPR, NIS2 and NERC CIP engineering controls, and the reporting clocks.

This is an ENGINEERING CHECK of a deployment description against rules a utility's security team will ask about. It is not a certification, an audit, or legal advice: NERC CIP
compliance is established by registered entities against the current standards, NIS2/GDPR obligations are national-law-dependent, and data-localisation rules differ by country and
sector. What it does give is (a) a machine-readable list of what a deployment is missing or contradicts, each with the rule it relates to, (b) deadlines computed exactly, so no
reporting clock is miscounted.

Deployment description (dict): ``region`` (US/EU/GCC/SOUTH_ASIA/AFRICA), ``country``, ``hosting`` (on_prem/private_cloud/public_cloud), ``endpoints`` (list of
{"name", "country", "purpose", "carries"} with carries in {"telemetry","personal","control","logs"}), ``encryption`` {"in_transit", "at_rest", "control_links"},
``personal_data`` {"meter_ids_pseudonymised", "retention_days", "dpia_done"}, ``access`` {"mfa", "esp_defined", "remote_access_via_intermediate"}, ``logging`` {"retention_days", "central"},
``incident`` {"contact_defined", "process_tested"}, ``supply_chain`` {"sbom", "signed_releases"}.
"""
from __future__ import annotations

from datetime import datetime, timedelta

LOCALISE = {"GCC", "SOUTH_ASIA"}     # regions where deployments are commonly required to keep data in-country; per-country confirmation still needed
EU_ADEQUACY_NOTE = "transfers outside the EU/EEA need an Article 44-49 GDPR basis; adequacy decisions change"


def _f(sev: str, rule: str, msg: str) -> dict:
    return {"severity": sev, "rule": rule, "message": msg}


def check(d: dict) -> dict:
    out: list[dict] = []
    region = d.get("region", ""); country = d.get("country", "")
    enc = d.get("encryption", {}); pdta = d.get("personal_data", {}); acc = d.get("access", {}); log = d.get("logging", {}); inc = d.get("incident", {}); sc = d.get("supply_chain", {})
    eps = d.get("endpoints", [])
    # ----- data localisation (country-level, applies where region typically requires it)
    if region in LOCALISE or d.get("localisation_required"):
        for e in eps:
            if e.get("country") != country and e.get("carries") in ("telemetry", "personal", "control", "logs"):
                out.append(_f("high", "LOCALISATION", f"endpoint '{e.get('name')}' in {e.get('country')} carries {e.get('carries')} out of {country}"))
        if d.get("hosting") == "public_cloud" and not d.get("in_country_region_confirmed"):
            out.append(_f("medium", "LOCALISATION", "public cloud hosting without a confirmed in-country region"))
    # ----- transport and storage encryption (all regions)
    if not enc.get("in_transit"):
        out.append(_f("high", "NIS2 Art.21 / CIP-012 / GDPR Art.32", "telemetry in transit is not encrypted"))
    if not enc.get("control_links"):
        out.append(_f("high", "CIP-012 / NIS2 Art.21", "control links are not authenticated and encrypted"))
    if not enc.get("at_rest"):
        out.append(_f("medium", "GDPR Art.32 / NIS2 Art.21", "data at rest is not encrypted"))
    # ----- GDPR (EU, and anywhere personal meter data of EU residents is processed)
    if region == "EU" or d.get("processes_eu_personal_data"):
        if not pdta.get("meter_ids_pseudonymised"):
            out.append(_f("high", "GDPR Art.5(1)(c), Art.25", "meter identifiers are not pseudonymised (data minimisation / protection by design)"))
        if pdta.get("retention_days") in (None, 0) or pdta.get("retention_days", 0) > 3650:
            out.append(_f("medium", "GDPR Art.5(1)(e)", "no defined retention limit or an unusually long one for consumption data"))
        if not pdta.get("dpia_done"):
            out.append(_f("medium", "GDPR Art.35", "no data protection impact assessment recorded for large-scale smart-meter processing"))
        for e in eps:
            if e.get("carries") == "personal" and e.get("country") not in d.get("eu_eea_countries", []) and not d.get("transfer_basis"):
                out.append(_f("high", "GDPR Art.44-49", f"personal data to {e.get('country')} without a documented transfer basis ({EU_ADEQUACY_NOTE})"))
    # ----- NIS2 (EU essential/important entities)
    if region == "EU":
        if not inc.get("contact_defined") or not inc.get("process_tested"):
            out.append(_f("high", "NIS2 Art.23", "incident reporting contact/process not defined and tested (24 h early warning, 72 h notification)"))
        if not sc.get("sbom"):
            out.append(_f("medium", "NIS2 Art.21(2)(d)", "no software bill of materials for supply-chain risk handling"))
    # ----- NERC CIP (US bulk electric system)
    if region == "US":
        if not acc.get("esp_defined"):
            out.append(_f("high", "CIP-005", "no electronic security perimeter defined"))
        if not acc.get("remote_access_via_intermediate"):
            out.append(_f("high", "CIP-005 R2", "interactive remote access not through an intermediate system with MFA"))
        if not acc.get("mfa"):
            out.append(_f("high", "CIP-005 R2 / CIP-007", "no multi-factor authentication"))
        if log.get("retention_days", 0) < 90 or not log.get("central"):
            out.append(_f("medium", "CIP-007 R4", "security event logs not centralised or kept < 90 days"))
        if not sc.get("sbom") or not sc.get("signed_releases"):
            out.append(_f("medium", "CIP-010 / CIP-013", "software provenance (SBOM, signed releases) not shown"))
    sev = {"high": 0, "medium": 0, "low": 0}
    for f in out:
        sev[f["severity"]] += 1
    return {"region": region, "findings": out, "counts": sev, "pass": sev["high"] == 0, "disclaimer": "engineering self-check, not a certification or legal advice"}


def nis2_deadlines(aware_at: datetime) -> dict:
    """NIS2 Art.23: early warning within 24 h of becoming aware, incident notification within 72 h, final report within one month of the notification."""
    notify = aware_at + timedelta(hours=72)
    month = notify.replace(year=notify.year + (notify.month // 12), month=notify.month % 12 + 1) if notify.day <= 28 else notify + timedelta(days=30)
    return {"early_warning_by": aware_at + timedelta(hours=24), "incident_notification_by": notify, "final_report_by": month}


def gdpr_breach_deadline(aware_at: datetime) -> datetime:
    """GDPR Art.33: notify the supervisory authority without undue delay and, where feasible, within 72 hours of becoming aware."""
    return aware_at + timedelta(hours=72)
