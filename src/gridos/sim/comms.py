"""Meter communications: DLMS-style framing + lossy-channel degradation study.

NOT a full DLMS/COSEM stack. Implemented: HDLC-style frame (flag | length | address | control | payload | CRC-16/X-25 | flag),
OBIS-coded register payloads, retry logic, corruption detection, and aggregate error under packet loss with/without
baseline estimation. Real meters need the vendor's COSEM association layer — see docs/SCALE.md.
"""
from __future__ import annotations

import struct

import numpy as np

FLAG = 0x7E
OBIS_ACTIVE_POWER = bytes([1, 0, 1, 7, 0, 255])        # 1-0:1.7.0*255  instantaneous active power (+)


class FrameError(Exception):
    pass


def crc16_x25(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc ^ 0xFFFF


def encode_read_response(meter_id: int, value_w: float, obis: bytes = OBIS_ACTIVE_POWER, seq: int = 0) -> bytes:
    payload = struct.pack("!H6sBf", 3, obis, 2, value_w)             # class 3 (register), attribute 2 (value)
    body = struct.pack("!HHB", len(payload) + 5, meter_id & 0xFFFF, seq & 0xFF) + payload
    crc = crc16_x25(body)
    return bytes([FLAG]) + body + struct.pack("!H", crc) + bytes([FLAG])


def decode_read_response(frame: bytes):
    if len(frame) < 8 or frame[0] != FLAG or frame[-1] != FLAG:
        raise FrameError("framing")
    body, crc = frame[1:-3], struct.unpack("!H", frame[-3:-1])[0]
    if crc16_x25(body) != crc:
        raise FrameError("crc")
    if len(body) < 5 + 13:                                     # header (5) + class/obis/attr/value (13): a frame with a valid CRC can still be short
        raise FrameError("length")
    length, meter_id, seq = struct.unpack_from("!HHB", body)
    if length != len(body):
        raise FrameError("length")
    cls, obis, attr, value = struct.unpack_from("!H6sBf", body, 5)
    return {"meter_id": meter_id, "seq": seq, "class": cls, "obis": obis, "attr": attr, "value_w": value}


def lossy_poll(n_meters: int = 5000, p_loss: float = 0.1, p_corrupt: float = 0.05, retries: int = 2, seed: int = 0) -> dict:
    """Poll meters over a channel that drops and bit-corrupts frames; CRC must catch every corruption."""
    rng = np.random.default_rng(seed)
    ok = corrupt_caught = corrupt_missed = failed = attempts_total = 0
    for m in range(n_meters):
        truth = float(rng.uniform(50, 3000))
        done = False
        for a in range(retries + 1):
            attempts_total += 1
            if rng.random() < p_loss:
                continue
            frame = bytearray(encode_read_response(m, truth, seq=a))
            corrupted = rng.random() < p_corrupt
            if corrupted:
                i = int(rng.integers(1, len(frame) - 1))
                frame[i] ^= 1 << int(rng.integers(0, 8))
            try:
                d = decode_read_response(bytes(frame))
                if corrupted and abs(d["value_w"] - truth) > 1e-3:
                    corrupt_missed += 1
                ok += 1; done = True; break
            except FrameError:
                corrupt_caught += 1
        failed += not done
    return {"meters": n_meters, "p_loss": p_loss, "retries": retries, "read_success": ok / n_meters,
            "failed_reads": failed, "corrupt_frames_rejected": corrupt_caught, "corrupt_accepted": corrupt_missed,
            "avg_attempts": attempts_total / n_meters}


def aggregate_under_loss(n: int = 1_000_000, shards: int = 1000, losses=(0.0, 0.05, 0.2, 0.5), seed: int = 0) -> list[dict]:
    """Aggregate demand error when a fraction of meter reads is lost: counting zeros vs baseline estimation."""
    from .scale import MeterFleet
    fleet = MeterFleet(n, shards, seed)
    hour, f = 19.0, 50.0
    truth = fleet.gross_kw(hour, f).astype(np.float64)
    expected = (fleet._expected(hour, f) * fleet.model_err).astype(np.float64)
    rng = np.random.default_rng(seed + 7)
    rows = []
    for p in losses:
        got = rng.random(n) >= p
        raw = truth[got].sum()
        est = raw + expected[~got].sum()                      # fill missing reads from each meter's own baseline
        rows.append({"loss": p, "raw_error_pct": round(float(abs(raw - truth.sum()) / truth.sum() * 100), 3),
                     "estimated_error_pct": round(float(abs(est - truth.sum()) / truth.sum() * 100), 3)})
    return rows
