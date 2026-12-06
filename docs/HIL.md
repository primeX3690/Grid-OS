# Hardware-in-the-Loop
`HILBridge.exchange(setpoints) -> HILFrame` is a fixed-step contract. `LoopbackHIL` binds it to the software twin so controller code is validated before hardware. For Opal-RT (RT-LAB/OP5700) or RTDS (RSCAD), subclass `HILBridge` and implement the site transport (UDP / Modbus-TCP / IEC 61850 GOOSE). Controller code (`EdgeAgent`, synthetic inertia, black start) is transport-agnostic.

## Wire transport (v0.2)
`hil_udp.UdpHILTransport` implements a fixed-step binary UDP exchange (`GOSH` frame: version, seq, n, float64 channels; NaN = leave unchanged) with retry and a watchdog (`HILTimeout`, `watchdog_trips`). `HILPlantServer` answers from the software twin and is the loopback test target. A real Opal-RT/RTDS gateway only needs to speak the same frame and agree the channel list.
