"""Declarative tag mapping for legacy SCADA/EMS/RTU registers: YAML/JSON -> canonical Grid-OS telemetry, with no Python/Rust change per utility.

Each tag names a raw location (register space + address, or a single bit), its type/word order/endianness, an optional enum or scaling (linear ``scale``/``offset``, plus
``bcd``), a plausibility range and the canonical point id the rest of Grid-OS uses. Unmapped or out-of-range values become INVALID samples (never silently 0).
``validate()`` is what ``gridos onboard map-tags`` runs: duplicate tags/canonical ids, overlapping register ranges, bad types/bits, missing ranges for writables."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field

from .pal import Quality, Sample

TYPES = {"u16": 1, "s16": 1, "u32": 2, "s32": 2, "f32": 2, "bcd16": 1, "bcd32": 2, "bit": 1}


class TagMapError(ValueError):
    pass


def _swap(w: int) -> int:
    return ((w & 0xFF) << 8) | (w >> 8)


@dataclass
class Tag:
    tag: str
    canonical: str
    space: str = "holding"
    address: int = 0
    type: str = "u16"
    bit: int | None = None
    scale: float = 1.0
    offset: float = 0.0
    unit: str = ""
    lo: float = float("-inf")
    hi: float = float("inf")
    invert: bool = False
    enum: dict | None = None
    byte_order: str | None = None
    word_order: str | None = None
    writable: bool = False

    @property
    def words(self) -> int:
        return TYPES[self.type]


class TagMap:
    def __init__(self, tags: list[Tag], byte_order: str = "big", word_order: str = "big", device: str = "legacy"):
        self.tags, self.byte_order, self.word_order, self.device = tags, byte_order, word_order, device

    @classmethod
    def from_dict(cls, d: dict) -> "TagMap":
        dev = d.get("device", {})
        tags = []
        for t in d.get("tags", []):
            src = dict(t.get("source", {}))
            try:
                tg = Tag(tag=str(t["tag"]), canonical=str(t["canonical"]), space=src.get("space", "holding"), address=int(src["address"]), type=src.get("type", "u16"),
                         bit=src.get("bit"), scale=float(t.get("scale", 1.0)), offset=float(t.get("offset", 0.0)), unit=t.get("unit", ""),
                         lo=float(t.get("lo", float("-inf"))), hi=float(t.get("hi", float("inf"))), invert=bool(t.get("invert", False)),
                         enum={int(k): v for k, v in t["enum"].items()} if t.get("enum") else None, byte_order=src.get("byte_order"), word_order=src.get("word_order"),
                         writable=bool(t.get("writable", False)))
            except (KeyError, TypeError, ValueError) as e:
                raise TagMapError(f"bad tag entry {t!r}: {e}") from e
            tags.append(tg)
        return cls(tags, dev.get("byte_order", "big"), dev.get("word_order", "big"), dev.get("name", "legacy"))

    @classmethod
    def from_text(cls, text: str) -> "TagMap":
        text = text.strip()
        if text.startswith("{"):
            return cls.from_dict(json.loads(text))
        import yaml
        return cls.from_dict(yaml.safe_load(text))

    @classmethod
    def from_file(cls, path: str) -> "TagMap":
        return cls.from_text(open(path, encoding="utf-8").read())

    # ---------------------------------------------------------------- validation
    def validate(self) -> list:
        errs, seen_tag, seen_can, used = [], set(), set(), {}
        for idx, t in enumerate(self.tags):
            if t.type not in TYPES:
                errs.append(f"{t.tag}: unknown type {t.type!r} (known: {sorted(TYPES)})")
                continue
            if t.tag in seen_tag:
                errs.append(f"duplicate tag {t.tag}")
            if t.canonical in seen_can:
                errs.append(f"canonical point {t.canonical} mapped twice")
            seen_tag.add(t.tag); seen_can.add(t.canonical)
            if t.address < 0 or t.address > 0xFFFF:
                errs.append(f"{t.tag}: address {t.address} outside 0..65535")
            if t.type == "bit":
                if t.bit is None or not 0 <= int(t.bit) <= 15:
                    errs.append(f"{t.tag}: bit type needs bit 0..15")
            elif t.bit is not None:
                errs.append(f"{t.tag}: 'bit' given for non-bit type {t.type}")
            if t.scale == 0:
                errs.append(f"{t.tag}: scale 0")
            if t.lo > t.hi:
                errs.append(f"{t.tag}: lo > hi")
            if t.writable and (t.lo == float("-inf") or t.hi == float("inf")):
                errs.append(f"{t.tag}: writable tag needs finite lo/hi command limits")
            if t.enum and t.type == "bit":
                errs.append(f"{t.tag}: enum on a bit")
            for w in range(t.words):
                key = (t.space, t.address + w)
                if t.type == "bit":                                   # several bit tags may share one word
                    used.setdefault(key, set()).add(("bit", t.bit)); continue
                if key in used and (idx,) not in used[key]:
                    errs.append(f"{t.tag}: register {t.space}:{t.address + w} overlaps {sorted(map(str, used[key]))}")
                used.setdefault(key, set()).add((idx,))
        return errs

    # ---------------------------------------------------------------- decode
    def _words(self, t: Tag, regs: dict):
        ws = [regs.get((t.space, t.address + i)) for i in range(t.words)]
        return None if any(w is None for w in ws) else [int(w) & 0xFFFF for w in ws]

    def decode(self, regs: dict, ts: float) -> list:
        """regs: {(space, address): 16-bit word}. Returns Samples (INVALID where a word is missing, undecodable or out of range)."""
        out = []
        for t in self.tags:
            src = f"tagmap:{self.device}"
            ws = self._words(t, regs)
            if ws is None:
                out.append(Sample(t.canonical, 0.0, Quality.INVALID, ts, src)); continue
            bo, wo = t.byte_order or self.byte_order, t.word_order or self.word_order
            try:
                if t.type == "bit":
                    v = bool((ws[0] >> int(t.bit)) & 1) ^ t.invert
                    out.append(Sample(t.canonical, v, Quality.GOOD, ts, src)); continue
                words = [_swap(w) for w in ws] if bo == "little" else list(ws)     # now every word reads big-endian
                ordered = words if wo == "big" else words[::-1]                      # most significant word first
                if t.type == "u16":
                    val = ordered[0]
                elif t.type == "s16":
                    val = ordered[0] - 65536 if ordered[0] >= 32768 else ordered[0]
                elif t.type in ("u32", "s32", "f32"):
                    u = ordered[0] << 16 | ordered[1]
                    val = struct.unpack(">f", struct.pack(">I", u))[0] if t.type == "f32" else (u - 2 ** 32 if t.type == "s32" and u >= 2 ** 31 else u)
                else:                                                                  # bcd16 / bcd32
                    digits = "".join(f"{w:04x}" for w in ordered)
                    if any(c not in "0123456789" for c in digits):
                        raise ValueError("not BCD")
                    val = int(digits)
                v = val * t.scale + t.offset
                if t.enum is not None:
                    key = int(val)
                    if key not in t.enum:
                        out.append(Sample(t.canonical, 0.0, Quality.INVALID, ts, src)); continue
                    out.append(Sample(t.canonical, t.enum[key] if isinstance(t.enum[key], (int, float, bool)) else float(key), Quality.GOOD, ts, src)); continue
                ok = v == v and t.lo <= v <= t.hi
                out.append(Sample(t.canonical, float(v) if ok else 0.0, Quality.GOOD if ok else Quality.INVALID, ts, src))
            except (ValueError, struct.error):
                out.append(Sample(t.canonical, 0.0, Quality.INVALID, ts, src))
        return out

    def encode_write(self, canonical: str, value: float) -> dict:
        """{(space, address): word} for a writable analog tag (limits enforced here AND by CommandGate upstream)."""
        t = next((x for x in self.tags if x.canonical == canonical), None)
        if t is None or not t.writable:
            raise TagMapError(f"{canonical} is not a writable mapped point")
        if not (t.lo <= value <= t.hi):
            raise TagMapError(f"{canonical}: {value} outside [{t.lo}, {t.hi}]")
        raw = int(round((value - t.offset) / t.scale))
        if t.type in ("u16", "s16"):
            if not (-32768 <= raw <= 65535):
                raise TagMapError("value does not fit 16 bits")
            w = raw & 0xFFFF
            if self.byte_order == "little" and (t.byte_order or self.byte_order) == "little":
                w = (w & 0xFF) << 8 | w >> 8
            return {(t.space, t.address): w}
        raise TagMapError(f"writing type {t.type} is not supported by the declarative engine")
