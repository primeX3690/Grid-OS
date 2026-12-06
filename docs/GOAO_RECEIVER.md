# GOAO receiver (target side of the analog-output UDP frame)

`hil_driver.UdpBackend` sends one datagram per update to the real-time target. This page is the contract the target must implement, plus the reference code for it.
**Status: reference implementation, tested against itself in two languages. Not an RT-LAB / RSCAD model, not run on a DAC card** (no vendor model format or hardware was available).

## Frame (46 bytes, network byte order)
| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `GOAO` |
| 4 | 1 | version (= 1) |
| 5 | 4 | sequence number (u32, wraps) |
| 9 | 1 | bits (12 or 16) |
| 10 | 32 | 16 x int16 two's-complement DAC code, CH01..CH16 (order = `hil_channelmap.default_channels()`) |
| 42 | 4 | CRC32 (zlib/IEEE) over bytes 0..41 |

Code to volts: `V = code / (2^(bits-1) - 1) * v_range`, clamped to +-`v_range` (the -2^(bits-1) code is one LSB beyond the rail). Default card profile: OP5330/OP5340, +-10 V, 16 bit (`verified=False`: compare with the datasheet of the fitted card).

## Receiver behaviour (identical in `l1_twin/goao_rx.py` and `tools/goao/goao_rx.h`)
1. Length != 46 -> drop (`BAD_LEN`). CRC mismatch -> drop (`BAD_CRC`). Wrong magic/version -> drop (`BAD_HDR`). `bits` different from the configured resolution -> drop (`BAD_BITS`).
2. Sequence, wrap-safe signed distance d to the last accepted frame: d == 0 -> `DUP`, d < 0 -> `OLD` (both dropped); d > 1 -> accept and add d-1 to the gap counter.
3. Outputs change only when a frame is accepted. State: `WAITING` (nothing valid yet, 0 V) -> `LIVE`.
4. Watchdog: `LIVE` and no accepted frame for more than `watchdog_s` -> `SAFE` (counted once per outage). Policy `hold` keeps the last volts, `zero` drives 0 V. The next accepted frame returns to `LIVE`.
Defaults match `configs/gridos.toml`: `fail_policy = "hold"`, `watchdog_s = 0.5`.

## Files
- `src/gridos/l1_twin/goao_rx.py` - `GoaoReceiver` (+ `serve()` UDP loop for a Linux gateway host).
- `tools/goao/goao_rx.h` - the same state machine in C99, header only, no dependencies, no allocation: paste/include it in an RT-LAB C block or an RSCAD CBuilder component and write `volts[16]` to the analog outputs every model step.
- `tools/goao/goao_rx_demo.c` - minimal POSIX UDP gateway (`gcc -std=c99 -D_POSIX_C_SOURCE=200809L`), prints accepted frames.
- `tools/goao/goao_rx_replay.c` - test harness; `tests/test_goao_rx.py` replays 400 random records (truncation, bit flips, wrong resolution, duplicates, old frames, gaps, long pauses) through both implementations and compares return code, state, all 16 volts and all counters, for `hold` and `zero`. Needs gcc; skipped without it.

## What is left for the vendor model
Only the glue: receive a UDP payload in the model's communication block, call `goao_rx_feed(&rx, buf, len, now)` and `goao_rx_tick(&rx, now)` each step, write `rx.volts[i]` to channel i+1. Do not synthesise 50 us waveforms from the 1 ms frames in the receiver; do that in the real-time model (see docs/BAREMETAL.md).
