"""Layer 5 - CERC Deviation Settlement Mechanism (India), Regulations 2024: normal rate, buyer, general-seller and WS-seller charges per 15-minute block.

Source (read for this module): CERC (Deviation Settlement Mechanism and Related Matters) Regulations, 2024, notified 5 Aug 2024 (cercind.gov.in/regulations/192-Noti.pdf), Reg. 6-8.
Amendments read: First Amendment (in force 23.12.2024) and Second Amendment (in force 01.07.2025): both change only definitions and clause 8(8) (INFIRM POWER); the frequency-linked
tables in Reg. 8(1), 8(4), 8(7) used here were unchanged by them. NOT covered: RoR / MSW / ESS-specific rules (Reg. 8(2),(3),(5),(6)), infirm power, forced-outage clause 8(12), HP-DAM
clause 8(13); and the 'X factor' for WS sellers from 01.04.2026 is fixed by separate CERC order after consultation: it is an INPUT here (``x_pct``) and the function refuses to guess it.
Regulations are amended; ``REGULATION_AS_OF`` records what was read. Verify against the current CERC site before any commercial use.

Units: MW for block power, 15-minute blocks (energy = MW / 4 MWh), NR/RR/contract rate in INR/kWh, charge in INR. Return values are the amount PAYABLE by the entity
(positive) or RECEIVABLE (negative).
"""
from __future__ import annotations

from datetime import date

REGULATION_AS_OF = "CERC DSM Regs 2024 (5 Aug 2024) + 1st Amendment (23.12.2024) + 2nd Amendment (01.07.2025); read 2026-11"
F_BAND_LO, F_NOM = 49.90, 50.00


def normal_rate(acp_dam: float, acp_rtm: float, ancillary_charge: float) -> float:
    """Reg. 7: highest of (A) IDAM ACP, (B) RTM ACP, (C) 1/3 of each of IDAM, RTM and the ancillary-service charge; rounded to 2 decimals (all in paise/kWh)."""
    c = (acp_dam + acp_rtm + ancillary_charge) / 3.0
    return round(max(acp_dam, acp_rtm, c), 2)


# ------------------------------------------------------------------ buyers, Reg. 8(7)
def buyer_limits(schedule_mw: float, re_state: str | None = None) -> tuple[float, float | None]:
    """(VLB1 upper, VLB2 upper) in MW. re_state in {None, 're_rich', 'super_re_rich'}. A buyer with schedule < 400 MW has only two tiers: (min(20%,40 MW), None)."""
    if re_state == "re_rich":
        return 200.0, 300.0
    if re_state == "super_re_rich":
        return 250.0, 350.0
    if schedule_mw < 400.0:
        return min(0.20 * schedule_mw, 40.0), None
    return min(0.10 * schedule_mw, 100.0), min(0.15 * schedule_mw, 200.0)


def buyer_rate(direction: str, tier: int, f: float, two_tier: bool = False) -> tuple[float, bool]:
    """(multiple of NR, buyer_pays). direction 'over' (over-drawal, payable) or 'under' (under-drawal, receivable)."""
    if direction not in ("over", "under"):
        raise ValueError(direction)
    if two_tier:                                    # buyer with schedule < 400 MW: the Regulation defines only VLB(1) and VLB(2); they use the same tables (I) and (III) as the standard buyer
        tier = 1 if tier == 1 else 2
    if tier == 1:
        if direction == "under":
            if f < F_BAND_LO:
                return 1.0, False
            if f <= 50.00:
                return 0.90 + (50.00 - f) * 1.0, False            # +1 % of NR per 0.01 Hz below 50.00 -> 100 % at 49.90
            if f <= 50.05:
                return 0.90 - 0.08 * (f - 50.00) / 0.01, False    # -8 % per 0.01 Hz -> 50 % at 50.05
            if f < 50.10:
                return 0.0, False
            return 0.10, True
        if f < F_BAND_LO:
            return 1.5, True
        if f <= 50.00:
            return 1.0 + 0.05 * (50.00 - f) / 0.01, True          # +5 % per 0.01 Hz below 50.00 -> 150 % at 49.90
        if f <= 50.05:
            return 1.0 - 0.05 * (f - 50.00) / 0.01, True          # -5 % per 0.01 Hz -> 75 % at 50.05
        if f < 50.10:
            return 0.5, True
        return 0.0, True
    if tier == 2:
        if direction == "under":
            if f <= 50.00:
                return 0.80, False
            if f <= 50.05:
                return 0.50, False
            if f < 50.10:
                return 0.0, False
            return 0.10, True
        if f < 50.00:
            return 1.5, True
        if f <= 50.05:
            return 1.0, True
        if f < 50.10:
            return 0.75, True
        return 0.0, True
    if tier == 3:
        if direction == "under":
            return (0.0, False) if f < 50.10 else (0.10, True)
        if f < 50.00:
            return 2.0, True
        if f < 50.10:
            return 1.0, True
        return 0.5, True
    raise ValueError(tier)


def buyer_charge(schedule_mwh: float, actual_mwh: float, f_hz: float, nr_paise_kwh: float, re_state: str | None = None) -> dict:
    """One 15-minute block. Positive total = payable by the buyer."""
    sched_mw = schedule_mwh * 4.0; dev_mw = actual_mwh * 4.0 - sched_mw
    direction = "over" if dev_mw > 0 else "under"
    l1, l2 = buyer_limits(sched_mw, re_state); two = l2 is None
    mag = abs(dev_mw); bounds = [0.0, l1] + ([l2] if l2 is not None else []) + [float("inf")]
    parts, total = [], 0.0
    for t in range(len(bounds) - 1):
        seg = max(0.0, min(mag, bounds[t + 1]) - bounds[t])
        if seg <= 0:
            continue
        mult, pays = buyer_rate(direction, t + 1, f_hz, two_tier=two)
        kwh = seg / 4.0 * 1000.0
        inr = kwh * nr_paise_kwh / 100.0 * mult
        signed = inr if (pays or direction == "over") else -inr       # receivable when the buyer under-draws and the table says "receivable"
        parts.append({"tier": t + 1, "mw": seg, "multiple_of_nr": mult, "inr": signed}); total += signed
    return {"deviation_mw": dev_mw, "limits_mw": (l1, l2), "frequency_hz": f_hz, "parts": parts, "payable_inr": total}


# ------------------------------------------------------------------ general seller, Reg. 8(1)
def seller_limit_mw(schedule_mw: float) -> float:
    return min(0.10 * schedule_mw, 100.0)


def general_seller_rate(direction: str, within_limit: bool, f: float) -> tuple[float, bool]:
    """(multiple of RR, seller_pays). 'over' = over-injection (receivable), 'under' = under-injection (payable)."""
    if within_limit:
        if direction == "over":
            if 49.97 <= f <= 50.03:
                return 1.0, False
            if 50.03 < f <= 50.05:
                return 1.0 - 0.25 * (f - 50.03) / 0.01, False        # -25 % of RR per 0.01 Hz -> 50 % at 50.05
            if 49.90 <= f < 49.97:
                return 1.0 + 0.0215 * (49.97 - f) / 0.01, False      # +2.15 % per 0.01 Hz -> ~115 % at 49.90
            if f < 49.90:
                return 1.15, False
            if f < 50.10:
                return 0.0, False
            return 0.10, True
        if 49.97 <= f <= 50.03:
            return 1.0, True
        if 50.03 < f <= 50.05:
            return 1.0 - 0.075 * (f - 50.03) / 0.01, True            # -7.5 % per 0.01 Hz -> 85 % at 50.05
        if 49.90 <= f < 49.97:
            return 1.0 + 0.0715 * (49.97 - f) / 0.01, True           # +7.15 % per 0.01 Hz -> ~150 % at 49.90
        if f < 49.90:
            return 1.5, True
        return 0.85, True                                            # f > 50.05
    if direction == "over":
        return (0.0, False) if f < 50.10 else (0.10, True)
    if f >= 50.00:
        return 1.0, True
    if f >= 49.90:
        return 1.5, True
    return 2.0, True


def general_seller_charge(schedule_mwh: float, actual_mwh: float, f_hz: float, rr_inr_kwh: float) -> dict:
    sched_mw = schedule_mwh * 4.0; dev_mw = actual_mwh * 4.0 - sched_mw
    direction = "over" if dev_mw > 0 else "under"; lim = seller_limit_mw(sched_mw); mag = abs(dev_mw)
    parts, total = [], 0.0
    for within, seg in ((True, min(mag, lim)), (False, max(0.0, mag - lim))):
        if seg <= 0:
            continue
        mult, pays = general_seller_rate(direction, within, f_hz)
        inr = seg / 4.0 * 1000.0 * rr_inr_kwh * mult
        signed = inr if pays else (-inr if direction == "over" else inr)
        parts.append({"within_limit": within, "mw": seg, "multiple_of_rr": mult, "inr": signed}); total += signed
    return {"deviation_mw": dev_mw, "limit_mw": lim, "frequency_hz": f_hz, "parts": parts, "payable_inr": total}


# ------------------------------------------------------------------ wind / solar sellers, Reg. 8(4)
def ws_deviation_base_mwh(available_cap_mwh: float, schedule_mwh: float, on: date, x_pct: float | None) -> float:
    """Denominator of the deviation % (Reg. 6(2)): available capacity until 31.03.2026; from 01.04.2026 X% of available capacity + (100-X)% of schedule, X set by CERC order."""
    if on < date(2026, 4, 1):
        return available_cap_mwh
    if x_pct is None:
        raise ValueError("from 01.04.2026 the base needs X (a CERC order, not fixed in the Regulations): pass x_pct explicitly")
    return x_pct / 100.0 * available_cap_mwh + (100.0 - x_pct) / 100.0 * schedule_mwh


def ws_limits_pct(kind: str, on: date) -> tuple[float, float]:
    """(VLwS1, VLwS2) as % of the base. kind: 'solar' (incl. hybrid) or 'wind'."""
    late = on >= date(2026, 4, 1)
    if kind == "solar":
        return (5.0, 10.0) if late else (10.0, 15.0)
    if kind == "wind":
        return (10.0, 15.0) if late else (15.0, 20.0)
    raise ValueError(kind)


def ws_seller_charge(schedule_mwh: float, actual_mwh: float, available_cap_mwh: float, contract_rate_inr_kwh: float, kind: str, on: date, x_pct: float | None = None) -> dict:
    """Frequency-independent. Over-injection: VLwS1 @ contract rate, VLwS2 @ 90 %, beyond zero (receivable). Under-injection: VLwS1 @ 100 %, VLwS2 @ 110 %, beyond @ 200 % (payable)."""
    dev = actual_mwh - schedule_mwh
    base = ws_deviation_base_mwh(available_cap_mwh, schedule_mwh, on, x_pct)
    l1, l2 = (p / 100.0 * base for p in ws_limits_pct(kind, on))
    mag = abs(dev); over = dev > 0
    mults = (1.0, 0.90, 0.0) if over else (1.0, 1.10, 2.0)
    bounds = [0.0, l1, l2, float("inf")]
    parts, total = [], 0.0
    for t in range(3):
        seg = max(0.0, min(mag, bounds[t + 1]) - bounds[t])
        if seg <= 0:
            continue
        inr = seg * 1000.0 * contract_rate_inr_kwh * mults[t]
        signed = -inr if over else inr
        parts.append({"band": t + 1, "mwh": seg, "multiple_of_contract": mults[t], "inr": signed}); total += signed
    return {"deviation_mwh": dev, "deviation_pct": 100.0 * dev / base if base else 0.0, "limits_mwh": (l1, l2), "parts": parts, "payable_inr": total, "regulation": REGULATION_AS_OF}


def genco_block_payable(generator, block, injection_mw: float) -> float | None:
    """Convert canonical ABT power to block energy and apply the chosen seller model."""
    if generator.dsm_method == "GENERAL_SELLER_2024_MODEL":
        result = general_seller_charge(block.schedule_mw / 4, injection_mw / 4, block.frequency_hz,
                                       block.reference_rate_inr_kwh)
        return result["payable_inr"]
    if generator.dsm_method in ("SOLAR_SELLER_2024_MODEL", "WIND_SELLER_2024_MODEL"):
        result = ws_seller_charge(block.schedule_mw / 4, injection_mw / 4, block.available_mw / 4,
                                  block.reference_rate_inr_kwh, generator.kind.lower(), block.timestamp.date(), generator.ws_x_pct)
        return result["payable_inr"]
    return None
