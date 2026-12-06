"""Layer 5 - AT&C loss accounting (Aggregate Technical & Commercial loss, the distribution-utility metric used in India) and deviation settlement.

AT&C loss % = 100 * (1 - billing_efficiency * collection_efficiency), with
    billing efficiency    = energy billed / energy input
    collection efficiency = revenue collected / revenue billed
so it mixes physical loss, theft/metering error and non-payment. ``decompose`` separates what the physics explains (technical: I^2R and no-load, supplied by the line model or a
loss study) from the rest; the remainder is COMMERCIAL loss and is a gap to investigate, not proof of theft (see ``l5_intel.differential`` for the I^2R-aware balance).

Deviation settlement: for each block (15 min) the deviation is actual - scheduled. A settlement table is a regulatory object (bands and multiples of a reference rate that change by
order), so ``settle`` takes the BANDS AS INPUT and never hard-codes a regulator's rates; the module only does the exact arithmetic (Decimal, per block, with the direction rule:
over-drawal / under-injection pay, under-drawal / over-injection are paid at a lower rate or not at all, as the table says).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal


def atc(energy_input_kwh: float, energy_billed_kwh: float, revenue_billed: float, revenue_collected: float) -> dict:
    if energy_input_kwh <= 0 or revenue_billed <= 0:
        raise ValueError("input energy and billed revenue must be > 0")
    if energy_billed_kwh > energy_input_kwh * (1 + 1e-9):
        raise ValueError("billed energy exceeds input: metering or period mismatch")
    be = energy_billed_kwh / energy_input_kwh; ce = revenue_collected / revenue_billed
    return {"billing_efficiency": be, "collection_efficiency": ce, "atc_loss_pct": 100.0 * (1.0 - be * ce), "distribution_loss_pct": 100.0 * (1.0 - be)}


def decompose(energy_input_kwh: float, energy_billed_kwh: float, technical_loss_kwh: float, revenue_billed: float, revenue_collected: float) -> dict:
    """technical = what the model explains; commercial (energy) = the rest of the gap; non-payment = what was billed but not collected."""
    a = atc(energy_input_kwh, energy_billed_kwh, revenue_billed, revenue_collected)
    gap = energy_input_kwh - energy_billed_kwh
    comm = gap - technical_loss_kwh
    tech_pct = 100.0 * technical_loss_kwh / energy_input_kwh
    return {**a, "technical_loss_pct": tech_pct, "commercial_energy_loss_pct": 100.0 * comm / energy_input_kwh, "non_payment_pct_of_billed": 100.0 * (1 - a["collection_efficiency"]),
            "technical_exceeds_gap": comm < -1e-9, "note": "negative commercial loss means the technical-loss estimate is larger than the whole gap: the estimate or the meters are wrong" if comm < -1e-9 else
            "commercial loss is the residual after the technical estimate; it needs field verification before it is called theft"}


@dataclass
class Band:
    """Deviation band as a fraction of the schedule (or an absolute MW) with a rate multiple of the reference price. ``upper`` is exclusive; None = unbounded."""
    lower: float
    upper: float | None
    rate_multiple: float


def settle(schedule_mwh: list[float], actual_mwh: list[float], reference_price: str | float, over_bands: list[Band], under_bands: list[Band], currency: str = "INR",
           relative: bool = True, over_is_payer: bool = True) -> dict:
    """Per-block settlement. ``over_bands`` apply when actual > schedule (drawal side: pays) and ``under_bands`` when actual < schedule. ``rate_multiple`` may be 0 or negative to
    express 'not paid' / 'refund'. Every block's charge is Decimal; the total equals the sum of blocks exactly."""
    ref = Decimal(str(reference_price)); total = Decimal("0"); rows = []
    q = Decimal("0.01")
    for i, (s, a) in enumerate(zip(schedule_mwh, actual_mwh)):
        dev = Decimal(str(a)) - Decimal(str(s)); mag = abs(dev)
        measure = (mag / Decimal(str(s)) if (relative and s) else mag)
        bands = over_bands if dev > 0 else under_bands
        charge = Decimal("0"); rem = mag
        # marginal bands: each band's multiple applies to the part of the deviation inside it (``measure`` units converted back to MWh)
        scale = Decimal(str(s)) if (relative and s) else Decimal("1")
        for b in bands:
            lo = Decimal(str(b.lower)) * scale; hi = (Decimal(str(b.upper)) * scale) if b.upper is not None else None
            if mag <= lo:
                continue
            part = (min(mag, hi) if hi is not None else mag) - lo
            charge += part * ref * Decimal(str(b.rate_multiple))
        charge = charge.quantize(q, ROUND_HALF_EVEN) * (1 if (dev > 0) == over_is_payer else 1)
        sign = Decimal(1) if dev > 0 else Decimal(-1) if dev < 0 else Decimal(0)
        payer_sign = sign if over_is_payer else -sign
        signed = (charge * payer_sign) if (dev != 0 and charge != 0) else Decimal("0.00")
        rows.append({"block": i, "schedule_mwh": float(s), "actual_mwh": float(a), "deviation_mwh": float(dev), "charge": signed}); total += signed
    return {"currency": currency, "blocks": rows, "total": total, "note": "bands are inputs: load them from the regulator's current order"}
