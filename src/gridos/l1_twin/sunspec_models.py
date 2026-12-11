"""SunSpec Modbus: walk the model chain from the 'SunS' marker and decode inverter models 101/102/103 (integer + scale-factor form) into engineering units.
Scope: inverter models 101-103 only (the ones DER gateways read for P/Q/V/f/status). Models 111-113 (float), 12x controls and 7xx are not decoded here;
unknown models are skipped by their declared length so a mixed device still parses. 'Not implemented' sentinels (0x8000 / 0xFFFF / 0x80000000) become None."""
from __future__ import annotations

MARKER = (0x5375, 0x6E53)                      # "SunS"
INV = {101: "single_phase", 102: "split_phase", 103: "three_phase"}
STATES = {1: "OFF", 2: "SLEEPING", 3: "STARTING", 4: "MPPT", 5: "THROTTLED", 6: "SHUTTING_DOWN", 7: "FAULT", 8: "STANDBY"}


class SunSpecError(ValueError):
    pass


def _s16(w): return w - 65536 if w >= 32768 else w


def _val(raw: int, sf: int | None, signed: bool = True):
    if (signed and raw == 0x8000) or (not signed and raw == 0xFFFF):
        return None
    v = _s16(raw) if signed else raw
    if sf is None:
        return v
    if sf == -32768 or not -10 <= _s16(sf) <= 10:
        return None
    return v * 10.0 ** _s16(sf)


def find_models(regs: list, base: int = 0) -> dict:
    """regs: 16-bit register words starting at the 'SunS' marker (offset ``base``). Returns {model_id: (offset_of_body, length)}."""
    if len(regs) < 4 or (regs[base], regs[base + 1]) != MARKER:
        raise SunSpecError("SunS marker not found")
    o, out = base + 2, {}
    while o + 2 <= len(regs):
        mid, ln = regs[o], regs[o + 1]
        if mid == 0xFFFF:
            break
        if o + 2 + ln > len(regs):
            raise SunSpecError(f"model {mid} (len {ln}) runs past the end of the capture")
        out.setdefault(mid, (o + 2, ln))
        o += 2 + ln
    return out


def decode_inverter(regs: list, base: int = 0) -> dict:
    models = find_models(regs, base)
    mid = next((m for m in (103, 102, 101) if m in models), None)
    if mid is None:
        raise SunSpecError("no inverter model 101/102/103 present")
    b, ln = models[mid]
    if ln < 50:
        raise SunSpecError(f"inverter model {mid} too short ({ln} < 50)")
    r = lambda i: regs[b + i]
    sf = lambda i: _s16(r(i))
    out = {"model": mid, "kind": INV[mid],
           "ac_current_a": _val(r(0), sf(4)), "phase_current_a": [_val(r(i), sf(4)) for i in (1, 2, 3)],
           "phase_voltage_v": [_val(r(i), sf(11)) for i in (8, 9, 10)],
           "ac_power_w": _val(r(12), sf(13)), "frequency_hz": _val(r(14), sf(15)), "apparent_va": _val(r(16), sf(17)), "reactive_var": _val(r(18), sf(19)),
           "power_factor_pct": _val(r(20), sf(21)), "energy_wh": None if (r(22), r(23)) == (0xFFFF, 0xFFFF) else (r(22) << 16 | r(23)) * 10.0 ** sf(24),
           "dc_voltage_v": _val(r(27), sf(28)), "dc_power_w": _val(r(29), sf(30)), "cabinet_temp_c": _val(r(31), sf(35)), "state": STATES.get(r(36), f"UNKNOWN({r(36)})"),
           "events": (r(38) << 16 | r(39))}
    return out
