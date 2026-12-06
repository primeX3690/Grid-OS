# Coverage of the "regions / cascade / AT&C / refinery / Monte Carlo ..." notes (round 13b)

Every point of the note, where it lives, and the verdict. **EXISTS** = built in an earlier round; **ADDED** = built now; **LIMIT** = built, with a limit that the note does not mention.
Railway / metro material was removed from the repository in this round (see the last section): it is a different sector.

## Part 1: capabilities in the note
| Point in the note | Verdict | Where (module / scenario / test) |
|---|---|---|
| Cascading failure, N-1 security, re-dispatch to stop a blackout | EXISTS | `l1_twin/cascade`, `cascade-protection`, `cascade-full`, `contingency-sweep`, `n2-ac`, `ne39-cascade`; tests `test_cascade*.py` |
| AT&C loss: T&D + theft + non-payment; substation-vs-meters energy audit | EXISTS | `l5_intel/differential` (feeder/transformer balance with meter accuracy classes), `atc_loss`, `billing_anomaly`; scenarios `loss-detection`, `differential-grid`, `atc-loss`, `billing-settlement` |
| "Theft detection 90 %+ accuracy" | **LIMIT** | measured on a synthetic 40-transformer x 30-consumer network: precision 1.0 / recall 1.0 for 10-35 % bypass, **recall 0.4 at 5 % bypass**; a billed drop is an anomaly to inspect, not proof of theft. Real accuracy needs real feeder data |
| 5-layer asynchronous architecture, edge AI + cloud forecasting in parallel, relays trip in ms | EXISTS | `interlayer`, `layer-bus`, `latency`, `distance_relay`; LSTM is optional (`forecast.LSTMModel`, needs PyTorch; the default models are seasonal-naive and gradient boosting) |
| Predictive generation sync: renewable forecast + AGC | EXISTS | `forecast`, `preemptive-solar`, `solar-policy`, AGC in `edge_agent` and `montecarlo` |
| Dynamic islanding (microgrids) | EXISTS | `microgrid-islanding`, `l4_ai/islanding`, `microgrid` |
| Power-factor correction: STATCOM, capacitor banks | EXISTS | `l4_ai/reactive` (bank controller, STATCOM set-point, resonance check), scenario `phase-reactive` |
| Smart-meter tamper alerts; tamper-proof ledger (DAG) | EXISTS | `meter-tamper`, `l2_mesh/tamper_ledger`, `dag`, Go meter gateway |
| Act 3-4: N-1 + re-dispatch | EXISTS | `cascade`, `adequacy`, `uc`, `uc118` |
| Act 5: OLTC + shunt voltage back to 0.90 pu | EXISTS | scenario `voltage` (tap changer + shunt control) |
| Act 6-7: HVDC support, UFLS | EXISTS | `hvdc`, `hvdc-dc`, `mtdc`, `synthetic-inertia`, `protection` |
| PLL resynchronisation of an island | EXISTS | `resync-pll`, `l1_twin/resync` |
| False-data injection detection | EXISTS + ADDED | `fdi-attack` (state estimation + PMU cross-check, stealth attack shown), round 13 safe mode `safe-mode` |
| Cross-border trading India-Nepal-Bangladesh: accounting, scheduling, deviation settlement | EXISTS | `cross-border`, `border-gate`, `article6`, `cerc-dsm`, `l3_packets/clearing` (FX pegs, INR/NPR/BDT) |
| GCC thermal derating (DLR) | EXISTS | `l1_twin/dlr` (IEEE 738), `thermal-routing`, `transformer-thermal` |
| Refinery micro-grids: fast load shedding + islanding | EXISTS | `refinery-islanding`, `refinery-dynamic`, CSV loader `refinery_islanding_io` |
| **Monte Carlo with 1,000 random shocks, system must not crash** | **ADDED** | scenario `mc-1000` (4 x 1000 shocks; 0 crashes, 0 non-finite; 1.8 ms per 600 s shock). The stress case also shows the grid itself leaves the band in many draws without storage (P(below UFLS) 48 %, with storage 12 %): "software does not crash" is true, "the grid never fails" is not claimed |

## Part 2: the 5 regional changes
| Point | Verdict | Where |
|---|---|---|
| 1. Protocol adapters: DNP3, IEEE 2030.5, IEC 61850, IEC 104; CIM inside | EXISTS | `l1_twin/pal` (Modbus, DNP3, GOOSE, IEC 104 adapters, one point map), `ieee2030_5`, `iec61850` (GOOSE), `l5_intel/cim` (61970/61968 style). 60 Hz vs 50 Hz: `regionconf` (round 13) |
| 2. Region modules on/off: Africa/S. Asia NTL + edge AI + **prepaid meters** | NTL, edge AI EXISTS; **prepaid ADDED** | `differential`, `edge-tsdb` (>100x less data upstream); `l5_intel/prepaid` (balance engine on the meter, offline, safe-disconnect policy, STS-like tokens) |
| 2. Arab: heat, dust, desalination, mega-solar balance | EXISTS | `dlr`, `transformer_thermal`, `desalination`, `pv-storm` |
| 2. EU: cross-border, negative prices, OCPP | EXISTS | `border-gate`, `curtailment-negative-price`, `flex-connection`, `ocpp`, `ocpp201`, `iso15118` (scheduling only) |
| 2. USA: wildfire, AI data centres | EXISTS | `wildfire-psps`, `dc-demand-response`, `dc-pulse`, `dc-firming` |
| 3. NERC CIP, GDPR/NIS2, data localisation | EXISTS (self-check, not certification) | `l5_intel/regional_compliance`, scenario `regional-compliance`; CIP/NIS2 certification itself is legal work (docs/DATA_NEEDED.md) |
| 4. **Multi-currency ($ EUR AED SAR INR), multi-tariff, tax, time-of-use** | **ADDED** | `l5_intel/tariffs` (Decimal, banker's rounding, exact-sum invoices, plan validation, tax stack, demand charge, export credit, FX only from pegs/snapshots), scenario `multi-tariff`, per-region currency + plan in `regionconf` |
| 4. Dashboard: English, Arabic (RTL), French, Spanish, local languages | EXISTS (shell only) | `ui/src/i18n.ts` (en, ar RTL, fr, es, hi): header, demo bar, currency/number formatting. Engineering panels stay English until a reviewed translation exists (native-speaker review is yours to arrange) |
| 5. Hybrid online + offline: edge agent autonomous | EXISTS | `network-down` (no internet, mesh or GPS), `edge_agent`, `safe-mode` |

## Part 3: per-region problems (USA / EU / GCC)
USA DLR (15-30 % more capacity claim is NOT adopted: it depends on the line, weather and conductor; `dlr` computes it per case) and data-centre peak shaving (`dc-demand-response`: 60 MW reduction from a 130 MW draw, notice 10 min and 1 min,
critical load untouched). EU curtailment optimiser + flexible connections (`curtailment-negative-price`, `flex-connection`). GCC load-shifting of desalination (`desalination`) and transformer thermal twin (`transformer-thermal`).
The figures quoted in the note (30 TWh, EUR 4.2 bn, "5-7 years") are not verified here and are not used by any calculation.

## Part 4: what to show (simulation proof)
N-1 / cascade, AT&C / theft, FDI + PLL, Monte Carlo: all four are scenarios in the master demo (`python -m gridos.demo`). Peak reduction "X % of 100 MW": `dc-demand-response` (data centre) and `synthetic-inertia`.
Millisecond fault recovery: relay + UFLS are simulated at 10-50 ms steps (docs/BAREMETAL.md says what a real-time target adds). No internet/GPS islanding: `network-down`. Protocol latency and scalability: `latency`, `scale`, `scale-mp`, `tools/tick_profile.py`.

## Removed in this round: railway / metro
Deleted `gridos/rail/`, `tests/test_rail_regen.py`, scenarios `rail-regen`, `rail-eu-smoothing`, `rail-gcc-thermal`, `metro-regen`, the three region features `rail_*`, every railway row in README / docs
(DOMAINS, CENTRAL_AND_VIDEO, ARCHITECTURE, ROADMAP, REGION, REGIONAL), and the railway claims in the code comments. The demo area's load "rail" is now "municipal". The generic pieces stay because they serve other sectors:
`l1_twin/dlr` (any overhead line), data-centre modules, `datacenter`. `tests/test_tariffs_prepaid_mc.py::test_no_railway_or_metro_code_scenario_or_doc_is_left` fails if any of it comes back.
Old changelog entries still describe the earlier rounds as they happened.
