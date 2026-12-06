# Co-simulation exchange (0.5 s) — design, guarantees, how to attach NS-3 / OMNeT++

**Level of detail.** The power system stays at RMS/phasor level (swing equation + AC power flow). No EMT. The exchange step is
0.5 s (`exchange_step_seconds` in the grid spec); protection and power flow inside run every 0.1 s.

**Lock-step.** `CoSimMaster` advances the power federate one step, ships telemetry up, receives commands down, and schedules the
command at its *arrival time* inside the next step. A command that misses `deadline_s` is counted (`deadline_misses`), never
applied late silently; local edge protection never waits for the network.

**Wire frame** (`gridos/cosim/protocol.py`): `GOCS | ver | type (0 DATA,1 ACK) | channel | step u32 | len u32 | payload | CRC32`.
Channel 0 = telemetry (power → comm), channel 1 = commands (comm → power). JSON payloads.

**Guarantees, each covered by tests/test_cosim.py**
| Hazard | Mechanism | Evidence |
|---|---|---|
| packet loss | ACK + retransmission (RTO 60 ms, bounded tries) | 120 steps at 30 % loss all delivered |
| duplication | receiver de-duplicates by step id | duplicates counted, delivered once |
| reordering | in-order reassembly buffer | `exactly_once_in_order` |
| bit corruption | CRC32, frame dropped | every single-bit flip rejected |
| outage | retransmit until the link returns | 0.4 s blackout survived |
| permanent loss | sender gives up, receiver declares a **gap** after `gap_timeout_s` and moves on | `failed`/`gaps` reported — no silent desync |
| late data | deadline check at the master | `deadline_misses` |
Real-socket check: `UdpEndpoint` pair through `UdpImpairProxy` (25 % loss, 10 % duplication) delivers 25/25 steps each way in order.

**Attaching a network simulator.**
* **ns-3 (done, tested).** `pip install ns3`; `gridos.cosim.ns3_link.Ns3Link` has the same `transmit()` interface as `SimLink`, so
  `ReliableChannel(Ns3Link(delay_ms=25, loss=0.3, run=1), Ns3Link(...))` runs the exchange over a real ns-3 point-to-point link
  (data rate, delay, serialization and the packet error model are ns-3's; duplication/bit-corruption are added by the wrapper
  because ns-3 has no such feature). `run_cascade("central", comms={"engine": "ns3", ...})` drives the cascade automation over it. **Finding:** with ns-3's deterministic
  streams the *centralised* automation reacts 0.23 s after detection at 0 % loss, 0.29 s at 10 %, but 0.43 s at 30 % loss — one retransmission too
  many and the breaker (it trips 0.4 s after the first overloaded 0.1 s sample) goes first; link down = no automation. The edge guard needs no
  link and is unaffected. Loss patterns are reproducible (explicit RNG streams).
  ns-3's clock is global — call `reset_world()` before each run. Import prints harmless cling warnings.
* **Any external process (done, tested with the reference federate).** `ExternalControlFederate` + `run_external` talk to a separate
  process over UDP with the frames above; the federate must answer every step. `tools/external_comm_sim_example.py` is a complete one.
* **OMNeT++ (not run).** It is not installable in the build environment. Use the same UDP path: an INET `UdpApp`
  module with a real-time socket scheduler/ext-interface that carries the frame bytes; no OMNeT++ code is shipped or tested here.
