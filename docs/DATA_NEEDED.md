# What is synthetic, what stays your data, what cannot be done in a sandbox (round 13)

## Synthetic demo data (`data/demo/`, `gridos demo-data`)
All files start with `SYN_`, names carry `SYN-`, `MANIFEST.json` says `"synthetic": true` with seed and SHA-256 per file; the generator is deterministic. Every file is read by the REAL loader (`gridos.demo.data.verify`):
refinery sites A/B (gens + loads CSV) | hourly demand for IN/NP/EU/ME/US with ~0.3 % missing values | six transformer heat-run reports + 2-day loading with one planted cooling fault (SYN-TX-04) |
24 segments x 30 days ignition history (30 events) | curtailment day with a negative-price window | 20 meters x 3 days with a stuck register, a spike, a negative and a gap | the data templates.
Replace a file by the real one with the same columns: no code change.

## Still your data (the code ships no default; the demo uses clearly flagged stand-ins)
| Item | Why it cannot be invented | Demo stand-in |
|---|---|---|
| Real transformer test reports | constants (x, y, R, time constants) are per unit; only IEC 60076-7 Annex E typical values are public | `SYN_transformer_heatrun_reports.csv` |
| Utility ignition history | segment-level history is not public; PG&E 57 reportable ignitions (2025) and the 68 % fast-trip reduction (self-reported) are anchors only | `SYN_ignition_history.csv` |
| Named refinery tie/load list | confidential | `SYN_siteA/B_*.csv` |
| Hydrogen net-back fraction | auction prices are contract prices, not site-gate value | `hydrogen/SYN_netback_DEMO.json` (0.4, flagged DEMO); `refdata.h2_value_inr_per_kg` refuses a call without it (tested) |

## Cannot be done in a software sandbox
ISO 15118 production stack (EXI, TLS, Plug&Charge PKI, conformance testing: only scheduling and sequencing are built) | hardware-in-the-loop (Opal-RT / RTDS) and legal review (CIP, NIS2 certification) |
native-speaker engineering review of the Arabic/French UI strings | re-check of the CERC regulation text before commercial use | US grid-code values (placeholder in `regionconf`).
