"""Deployment profiles: one software, different roles (design note: "the Android of grid software").

A profile says which modules run where and what each ASSUMES about hardware. The note contradicts itself on edge devices (a micro-controller on every
transformer vs nothing installed in villages); both are supported, and ``capabilities`` states plainly what each can and cannot do:
without hardware at a distribution transformer there is no phase switching, no per-DT tamper sensing and no flux/temperature at the DT; the control room can
still do feeder-level energy balance (localisation to the unmetered span), billing anomaly detection and system-level control.
"""
from __future__ import annotations

PROFILES = {
    "control_room": {"modules": ["l5_intel.*", "l4_ai.*", "l3_packets.*", "l2_mesh.*", "l1_twin.*", "interlayer.*", "dataplane.*"], "needs": []},
    "substation": {"modules": ["l4_ai.cascade_protection", "l4_ai.kinetic", "l4_ai.reactive", "l2_mesh.zerotrust", "ha.edge_node", "dataplane.edge_filter", "l1_twin.iec61850", "l1_twin.dnp3"], "needs": ["rtu"]},
    "dt_edge": {"modules": ["l1_twin.smart_meter", "l4_ai.phase_balance", "dataplane.edge_filter", "l2_mesh.hsm"], "needs": ["microcontroller", "phase_selector"]},
    "meter_only": {"modules": [], "needs": ["smart_meter"]},
    "central_core": {"modules": ["dataplane.ingest_gateway", "l5_intel.ami_vee", "l5_intel.differential", "l5_intel.billing_anomaly", "l4_ai.control_envelope", "l4_ai.feeder_reconfig", "l4_ai.reactive"],
                     "needs": ["existing_scada_hub", "feeder_meter", "dt_meter", "smart_meter"]},          # the zero-field-install deployment: analytics and slow control only
}

FEATURES = {
    "system_control_and_islanding": {"profile": "control_room", "hardware": []},
    "feeder_energy_balance": {"profile": "control_room", "hardware": ["feeder_meter", "dt_meter"]},
    "consumer_level_theft_ranking": {"profile": "control_room", "hardware": ["smart_meter"]},
    "meter_tamper_alarm": {"profile": "meter_only", "hardware": ["smart_meter"]},
    "phase_switching": {"profile": "dt_edge", "hardware": ["phase_selector", "microcontroller"]},
    "dt_thermal_monitoring": {"profile": "dt_edge", "hardware": ["temperature_sensor", "microcontroller"]},
    "capacitor_bank_control": {"profile": "substation", "hardware": ["switched_capacitor_bank", "rtu"]},
    "ev_load_shaping": {"profile": "control_room", "hardware": ["ocpp_chargers"]},
    "feeder_reconfiguration": {"profile": "central_core", "hardware": ["remote_tie_switch", "rtu"]},
    "central_theft_localisation": {"profile": "central_core", "hardware": ["existing_scada_hub", "feeder_meter", "dt_meter"]},
    "ami_energy_balance_with_vee": {"profile": "central_core", "hardware": ["existing_scada_hub", "smart_meter", "feeder_meter"]},
    "protection_and_fast_control": {"profile": "substation", "hardware": ["rtu", "relay_local"]},
}


def capabilities(installed: set[str]) -> dict:
    """What works with the hardware that exists. A missing item names exactly what it blocks."""
    ok = [f for f, spec in FEATURES.items() if all(h in installed for h in spec["hardware"])]
    blocked = {f: [h for h in spec["hardware"] if h not in installed] for f, spec in FEATURES.items() if any(h not in installed for h in spec["hardware"])}
    return {"enabled": ok, "blocked_by_missing_hardware": blocked}
