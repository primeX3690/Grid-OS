# Scale proof

**Design.** Meters are grouped into *edge shards* (one per feeder/substation controller). Each shard computes demand, flexible-load response and anomaly flags for its own meters and exports only aggregates; the central layer merges one number per shard. Central cost is O(shards), independent of the number of meters.

**Measured** (`gridos run scale`, numpy, one CPU process, this build sandbox; 1000 shards):

| meters | fleet step (all shards, 1 process) | meters/s | edge device (1 shard) | central merge | memory | spoof recall / false alarms |
|---|---|---|---|---|---|---|
| 100 k | 3.2 ms | 31 M | 0.07 ms | 0.003 ms | 2.5 MB | 100% / 0 |
| 1 M | 28.6 ms | 35 M | 0.06 ms | 0.002 ms | 25 MB | 100% / 0 |
| 5 M | 137.6 ms | 36 M | 0.08 ms | 0.002 ms | 125 MB | 100% / 0 |

Aggregation is exact against a dense float64 reference. Anomaly detection compares each meter with its own learned baseline (ratio test) — not a shard statistic.

**Caveats.** This is a vectorised aggregate-level model, not a per-meter protocol stack (DLMS/IEC 62056, comms latency, packet loss). Numbers will differ on a Ryzen 3 laptop; re-run the benchmark there before quoting them.

## Communications loss (v0.3)
`gridos run comms`: DLMS-style HDLC frame with CRC-16/X-25 and OBIS-coded payload. Every single-bit corruption is rejected (tested over all byte positions). With 10% frame loss and 2 retries, ~99% of reads succeed (avg 1.2 attempts). For aggregate demand with a random 20% of reads lost: counting missing meters as zero is 20.1% off; filling them from each meter's own baseline gives 0.007% error. Caveat: the loss here is random; correlated loss (a whole feeder dark while behaviour shifts) will hurt estimation more and is not yet modelled.
