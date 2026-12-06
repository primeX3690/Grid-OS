# Regional plug-ins (round 10)

One core engine (power flow + forecasting + anomaly detection), regional behaviour as modules. `gridos run regional` runs all 12 scenarios; `tests/test_regional.py` holds the property tests.

| Region / need | Module | What it does | What it does NOT claim |
|---|---|---|---|
| Refinery / captive plant (Jamnagar, Gulf) | `l4_ai/refinery_islanding.py` | Tie opens, island swing model, no-shed vs UFLS vs **fast load shed on the breaker signal** (pre-computed MW, priority order, relay+breaker latency). Example: no shedding trips the turbines at ~1.8 s; fast shed holds ~49.3 Hz with 43 MW shed vs 62 MW for UFLS | Not a dynamic study: single-machine equivalent, no motor re-acceleration or voltage. Critical loads are never shed; if that would be needed it says so |
| Random solar/wind disturbance | `sim/montecarlo.py` | Seeded AR(1) turbulence, cloud ramps, wind gusts, unit trip; paired runs with/without fast storage; p5/p1/worst nadir, P(UFLS) | No UFLS/trip model: nadir < 47.5 Hz is reported as "collapse probability", not as a frequency. Inertia/headroom/disturbance sizes are inputs |
| EU grid-connection queues | `l3_packets/flex_connection.py` | Firm vs **non-firm** connection, LIFO / pro-rata / priority, ramp+hold, curtailed % per user, reinforcement avoided | Limit never exceeded (tested, incl. ramp mode); economics of the offer are the developer's |
| VPP / DERMS | `l4_ai/derms_vpp.py` | Envelope, pro-rata/merit dispatch, stale-asset exclusion, EV latest-start rule (departure energy protected, V2G only above need) | Tests found and fixed two bugs in this module (forced EV charging ignored on inject requests; loosened bound) |
| GCC heat / transformer | `l1_twin/transformer_thermal.py` | IEC 60076-7 top-oil + hot-spot, ageing V=2^((θh−98)/6), max-K, load-transfer plan, twin-vs-measurement error. Rated load at 50 °C ambient: hot-spot 128 °C, ageing 32× | Typical constants: replace with the unit's test report. Cannot see cooling faults |
| Desalination / cooling | `l4_ai/water_energy.py` | LP: reservoir mass balance, min turn-down, ramp, hard evening cap; infeasible when the cap is below minimum-turndown power | Saving comes only from reservoir hours; cost-optimal plan raises the midday peak (70 vs 49 MW) |
| India AT&C / DSM | `l5_intel/atc_loss.py` | AT&C = 1 − billing×collection efficiency; technical vs commercial split; exact Decimal deviation settlement | Bands are **inputs** (example bands only); commercial loss is a gap to verify, not proof of theft |
| USA wildfire | `l4_ai/wildfire_psps.py` | Transparent risk heuristic, radial-tree isolation plan, customers/critical dropped, tie restoration, calibration refuses < 5 ignition events | Score is uncalibrated; needs the utility's ignition history |
| Compliance | `l5_intel/regional_compliance.py` | Localisation, GDPR, NIS2, NERC CIP findings; exact NIS2 (24 h/72 h/1 month) and GDPR (72 h) clocks | Engineering self-check, not certification or legal advice |
| EV protocol | `l1_twin/ocpp.py` | OCPP 1.6J framing, SetChargingProfile build/validate, stack-level/expiry/cap limit calculator | No transport/TLS profiles, no 2.0.1; max-profile is per connector |
| AI data centre | `datacenter/demand_response.py` | Deferrable compute → battery (reserve kept) → gensets (permit hours, start delay) | Critical load never touched; shortfall reported |
| Negative prices / curtailment | `l3_packets/curtailment_opt.py` | LP over export, battery, electrolyser, curtail; beats export-when-positive baseline | H2 value is an input; electrolyser min-load relaxed; no grid import |
| UI | `ui/src/i18n.ts` | en/ar/fr/es/hi shell, Arabic RTL, USD/EUR/AED/SAR/INR formatting | Engineering panels still English |

## Claims in your notes I did not build on (check before using in a deck)
* Figures such as "300 GWh curtailed in Q1 2026", "76 events > 1000 MW", "30 TWh / €4.2 bn Europe", "Africa loses 33 %" are unsourced here. Cite the original report or drop the number.
* "Old Siemens/GE software only works on old data" is marketing, not an engineering statement.
* "0.5 s saves the grid": protection relays act in milliseconds; GRID-OS is the supervisory layer above them, never a replacement.
* Phase imbalance is reduced by predictive dispatch, never "zero".

# Round 11: what was added, with the data it rests on

| Item | Module | Basis | Limits stated in the code |
|---|---|---|---|
| CERC DSM 2024 charges (normal rate, buyer, general seller, WS seller) | `l5_intel/cerc_dsm.py` | Notified text of 5 Aug 2024, Reg. 6-8, read in full; 1st (23.12.2024) and 2nd (01.07.2025) amendments read: they change only definitions and infirm-power clause 8(8) | RoR / MSW / ESS / infirm / forced-outage / HP-DAM clauses not implemented. WS-seller base from 01.04.2026 needs **X**, set by a separate CERC order: it is an input and the code refuses to guess it. Re-check the CERC site before commercial use |
| Multi-machine refinery island | `l4_ai/refinery_dynamic.py` | 4 machines, own angle/speed/governor, closed-form AVR-held bus; fast shed, **ROCOF-based shed** (deficit estimated from measured RoCoF, net of governor pick-up), contingency table. Agrees with the single-machine model on the nadir (49.33 vs 49.30 Hz); no shedding blacks out at 2.0 s; ROCOF scheme estimates 76.5 MW for a true 80 MW and sheds 43 MW | No voltage/exciter dynamics (V held at 1 pu), no turbine thermal limits, no motor re-acceleration. Loss of synchronism is reported, not hidden |
| Real site data in | `l4_ai/refinery_islanding_io.py` | CSV loader for gens and loads; refuses exporting sites and bad rows | The named-site tie/load list is confidential: it is your input |
| OCPP 2.0.1 | `l1_twin/ocpp201.py` | SetChargingProfile rules (purposes, kinds, TxProfile needs a transaction, schedule list, reason codes), NotifyEVChargingNeeds, GetCompositeSchedule | No transport/TLS, certificates or the rest of the message set |
| ISO 15118 scheduling | `l1_twin/iso15118.py` | PMax schedule from the station's composite schedule, EV planner (cheapest slots within PMax, shortfall reported), profile validation, AC sequence checker | No EXI, V2GTP, TLS, PKI/Plug&Charge, DC or -20 bidirectional: a certified stack is still required |
| IEC 60076-7 constants | `transformer_thermal.annex_e_onan_gt1mva()` | Non-normative Annex E values for ONAN > 1 MVA as published by SP Energy Networks (x 0.8, y 1.3, R 6, τo 210, τw 10, Δθhr 26, Δθor 52); gives 98 °C at rated load, 20 °C ambient | ONAF/OFAF not preset (no primary source checked). Heat-run test report of the actual unit still replaces it |
| Hydrogen value | `data/reference/in_h2_prices.json`, `refdata.h2_value_inr_per_kg` | SIGHT auctions: ammonia INR 49.75-64.74/kg (record INR 51.8), 10-year fixed; refinery hydrogen INR 279/kg (lowest), INR 387/kg (BPCL/HPCL) | These are contract prices, not a site-gate value: you must give the net-back fraction (no default) |
| Wildfire calibration | `wildfire_psps.load_ignition_csv` + `data/reference/wildfire_anchors.json` | Public anchors only (PG&E 57 reportable HFTD ignitions in 2025; 68 % reduction with fast-trip settings, self-reported); no segment-level history is public here | A threshold needs the utility's own segment-hour history; the loader and calibration are ready, the data is not |
| Dashboard | `ui/src/i18n.ts` | Arabic and French now cover panel titles, chart labels, table headers and buttons (en/ar/fr/es/hi still cover the shell) | Needs a native-speaker engineering review before release; es/hi panels still English |
