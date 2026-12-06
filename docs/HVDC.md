# HVDC in the coupled model

Two layers, both in `l1_twin/`:
* `hvdc.py` — quasi-steady link: loss model, power order with ramp, **frequency-difference support**, **emergency power control (EPC)**;
  appears in the frequency twin as controlled area imports and in the network solve as converter injections (VSC receiving-end
  voltage support, LCC reactive absorption). Works across 50 <-> 60 Hz because it acts on per-unit deviations.
* `hvdc_dynamic.py` — **DC-line transients** (two-terminal VSC, per unit on the link rating, 0.2 ms integration): DC-bus capacitor
  dynamics, series R-L cable, terminal A power control, terminal B DC-voltage PI (symmetric, so reversal needs no role swap),
  converter losses and current limit, AC-voltage-dependent capability, DC over-voltage power runback, DC pole-to-pole fault with
  millisecond blocking, 100 ms dwell and ramped restart. Plugged into `HVDCLink.dynamic`; the frequency twin then sees the DC-side
  behaviour instead of the loss formula.

| Case (120 MW link) | Measured |
|---|---|
| 100 MW order step | settles at 98.9 MW (losses), overshoot < 5 %, Vdc 0.99-1.01 pu |
| 0.2 s AC dip to 0.5 pu at the inverter | Vdc peaks 1.12 pu, no block, power capability follows AC voltage, full recovery |
| DC pole-to-pole fault | blocked in 0.2 ms, 0 MW for 0.15 s, restart ramp; recharge inrush limited to the converter rating |
| flow reversal +100 -> -100 MW | smooth, Vdc 0.98-1.01 pu |
| weak-area frequency nadir | constant power 48.84 Hz; frequency support 48.97; with emergency power 48.96; **support + DC fault at the nadir 48.80** |

**Limits.** RMS-level DC side only: no switching/EMT detail, no cable travelling waves, no DC breakers or bipole/pole-to-ground
asymmetry, a single (voltage-controlling) terminal. The restart inrush is the converter recharging its DC bus from the AC side,
clamped at the rating (a real scheme pre-charges through resistors). Parameters (C, L, R, gains, 0.1 s dwell) are illustrative.
