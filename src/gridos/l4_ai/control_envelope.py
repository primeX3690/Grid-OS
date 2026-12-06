"""What a CENTRAL controller can and cannot do over a given link (design note: "send the command from the central server to the old relays").

Each action has a deadline (the time within which it must take effect to be useful) and a reliability need. A link has a one-way latency distribution, a loss rate and a
retry policy. ``p_in_time`` is the probability that a command is delivered and acknowledged within the deadline with retries:  1 - loss_rt^k,  k = floor(deadline / rtt),
where ``loss_rt`` is the round-trip loss (1 - (1 - p)^2). The rule is blunt on purpose: protection and fast frequency actions belong to local relays / the converter's own
control; the centre can SET their settings and arm them. Minutes-scale actions (feeder reconfiguration, capacitor banks, meter disconnect, EV shaping) are fine centrally.
Latency figures are typical ranges, not measurements of any network (a measured chain for IEC 61850 GOOSE / MMS / 2030.5 / DLMS is in ``sim/latency_budget``).
"""
from __future__ import annotations

from dataclasses import dataclass

ACTIONS = {                                             # deadline seconds, required probability of in-time execution
    "line_protection_trip": (0.020, 0.9999),
    "ufls_stage_trip": (0.150, 0.999),
    "generator_load_rejection": (0.100, 0.9999),
    "dc_voltage_sag_ride_through": (0.004, 0.99999),
    "agc_setpoint": (4.0, 0.99),
    "cascade_load_shed_central": (0.40, 0.99),          # the demo's breaker timer is 0.5 s
    "hvdc_emergency_power": (1.0, 0.99),
    "capacitor_bank_switch": (30.0, 0.99),
    "feeder_reconfiguration": (300.0, 0.99),
    "meter_remote_disconnect": (300.0, 0.99),
    "ev_charge_profile": (60.0, 0.95),
    "tariff_or_dr_signal": (900.0, 0.9),
}
LINKS = {                                               # one-way latency s (typical p50, p99), per-packet loss
    "fibre_wan": (0.005, 0.020, 1e-4),
    "microwave_rf": (0.020, 0.100, 1e-2),
    "cellular_4g": (0.060, 0.600, 3e-2),
    "narrowband_rf_mesh": (0.300, 3.000, 8e-2),
    "satellite_geo": (0.300, 0.700, 1e-2),
}


@dataclass
class Verdict:
    action: str
    link: str
    deadline_s: float
    p_in_time: float
    required: float
    centralisable: bool
    reason: str


def p_in_time(deadline_s: float, p99_one_way_s: float, loss: float) -> float:
    rtt = 2.0 * p99_one_way_s                                   # a command and its acknowledgement, both at the tail latency
    k = int(deadline_s // rtt) if rtt > 0 else 1000
    if k <= 0:
        return 0.0
    loss_rt = 1.0 - (1.0 - loss) ** 2
    return 1.0 - loss_rt ** k


def assess(action: str, link: str, p99_s: float | None = None, loss: float | None = None) -> Verdict:
    dl, need = ACTIONS[action]; _, p99_d, loss_d = LINKS[link]
    p99 = p99_d if p99_s is None else p99_s; ls = loss_d if loss is None else loss
    p = p_in_time(dl, p99, ls)
    ok = p >= need
    if ok:
        why = "fits the deadline with retries"
    elif 2 * p99 > dl:
        why = f"round trip {2 * p99 * 1e3:.0f} ms exceeds the {dl * 1e3:.0f} ms deadline: must be local"
    else:
        why = f"in-time probability {p:.4f} below the required {need}"
    return Verdict(action, link, dl, p, need, ok, why)


def matrix(links: list[str] | None = None) -> dict:
    links = links or list(LINKS)
    return {a: {l: assess(a, l).centralisable for l in links} for a in ACTIONS}
