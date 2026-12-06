"""SunSpec-style model discovery and inverter control (Common model 1 + Immediate Controls model 123) over any register backend.

Discovery follows the SunSpec Modbus scheme: the marker "SunS" in two registers at the base address (40000), then a chain of
models each as [ID, L, data...], terminated by ID 0xFFFF / L 0.  Common model 1 has L = 66 (Mn, Md, Opt, Vr, SN, DA, Pad).
Model 123 field offsets below are written from recollection of the published layout (Conn at 4, WMaxLimPct at 5, WMaxLim_Ena at 9,
OutPFSet at 10, OutPFSet_Ena at 14, WMaxLimPct_SF at 23 ...), so **check them against the official SunSpec model-123 JSON before
connecting a real device**; they are a table (``M123``) so correcting them is a one-line change.  Scale factors are applied when
reading/writing percent and power factor.
"""
from __future__ import annotations

from .pmu import RegisterBackend

BASE = 40000
M123 = {"ID": 0, "L": 1, "Conn_WinTms": 2, "Conn_RvrtTms": 3, "Conn": 4, "WMaxLimPct": 5, "WMaxLimPct_WinTms": 6,
        "WMaxLimPct_RvrtTms": 7, "WMaxLimPct_RmpTms": 8, "WMaxLim_Ena": 9, "OutPFSet": 10, "OutPFSet_WinTms": 11,
        "OutPFSet_RvrtTms": 12, "OutPFSet_RmpTms": 13, "OutPFSet_Ena": 14, "VArWMaxPct": 15, "VArMaxPct": 16, "VArAvalPct": 17,
        "VArPct_WinTms": 18, "VArPct_RvrtTms": 19, "VArPct_RmpTms": 20, "VArPct_Mod": 21, "VArPct_Ena": 22,
        "WMaxLimPct_SF": 23, "OutPFSet_SF": 24, "VArPct_SF": 25}
M123_L = 24
M1_L = 66


def _s16(v: int) -> int:
    return v - 0x10000 if v >= 0x8000 else v


def _str_regs(s: str, n: int) -> list[int]:
    b = s.encode("ascii", "replace")[:2 * n].ljust(2 * n, b"\x00")
    return [(b[2 * i] << 8) | b[2 * i + 1] for i in range(n)]


def build_image(mn="GRIDOS", md="SIM-INV-100", ver="1.0", sn="0001", base: int = BASE) -> dict[int, int]:
    """Register image: marker, model 1, model 123 (limit 100.0 %, scale factor -1, PF 1.000 with SF -3), end model."""
    r: dict[int, int] = {}
    a = base
    r[a], r[a + 1] = 0x5375, 0x6E53                       # "SunS"
    a += 2
    r[a], r[a + 1] = 1, M1_L
    for i, v in enumerate(_str_regs(mn, 16) + _str_regs(md, 16) + _str_regs("", 8) + _str_regs(ver, 8) + _str_regs(sn, 16) + [1, 0]):
        r[a + 2 + i] = v
    a += 2 + M1_L
    m123 = a
    r[a], r[a + 1] = 123, M123_L
    for k in M123:
        r.setdefault(a + M123[k], 0)
    r[a + M123["Conn"]] = 1
    r[a + M123["WMaxLimPct"]] = 1000
    r[a + M123["OutPFSet"]] = 1000
    r[a + M123["WMaxLimPct_SF"]] = (-1) & 0xFFFF
    r[a + M123["OutPFSet_SF"]] = (-3) & 0xFFFF
    a += 2 + M123_L
    r[a], r[a + 1] = 0xFFFF, 0
    return r


def discover(backend: RegisterBackend, base: int = BASE, max_models: int = 64) -> dict[int, tuple[int, int]]:
    """Return {model id: (address of its ID register, length)}."""
    if (backend.read(base), backend.read(base + 1)) != (0x5375, 0x6E53):
        raise ValueError("no SunSpec marker at base address")
    out, a = {}, base + 2
    for _ in range(max_models):
        mid, ln = backend.read(a), backend.read(a + 1)
        if mid == 0xFFFF:
            return out
        out[mid] = (a, ln)
        a += 2 + ln
    raise ValueError("model chain does not terminate")


class SunSpecInverter:
    def __init__(self, backend: RegisterBackend, base: int = BASE):
        self.b = backend
        self.models = discover(backend, base)
        if 123 not in self.models:
            raise ValueError("device has no Immediate Controls model (123)")
        self.a123 = self.models[123][0]

    def _reg(self, name: str) -> int:
        return self.a123 + M123[name]

    def _sf(self, name: str) -> float:
        return 10.0 ** _s16(self.b.read(self._reg(name)))

    def common(self) -> dict:
        a = self.models[1][0] + 2

        def txt(off, n):
            raw = b"".join(bytes([(self.b.read(a + off + i) >> 8) & 255, self.b.read(a + off + i) & 255]) for i in range(n))
            return raw.split(b"\x00")[0].decode("ascii", "replace")
        return {"Mn": txt(0, 16), "Md": txt(16, 16), "Vr": txt(40, 8), "SN": txt(48, 16)}

    def set_power_limit_pct(self, pct: float) -> None:
        if not 0.0 <= pct <= 100.0:
            raise ValueError("percent out of range")
        self.b.write(self._reg("WMaxLimPct"), int(round(pct / self._sf("WMaxLimPct_SF"))) & 0xFFFF)
        self.b.write(self._reg("WMaxLim_Ena"), 1)

    def clear_power_limit(self) -> None:
        self.b.write(self._reg("WMaxLim_Ena"), 0)

    def power_limit_pct(self) -> float:
        return self.b.read(self._reg("WMaxLimPct")) * self._sf("WMaxLimPct_SF")

    def set_power_factor(self, pf: float) -> None:
        if not (-1.0 <= pf <= 1.0) or pf == 0:
            raise ValueError("power factor out of range")
        self.b.write(self._reg("OutPFSet"), int(round(pf / self._sf("OutPFSet_SF"))) & 0xFFFF)
        self.b.write(self._reg("OutPFSet_Ena"), 1)

    def power_factor(self) -> float:
        return _s16(self.b.read(self._reg("OutPFSet"))) * self._sf("OutPFSet_SF")

    def connect(self, on: bool) -> None:
        self.b.write(self._reg("Conn"), 1 if on else 0)

    def connected(self) -> bool:
        return bool(self.b.read(self._reg("Conn")))
