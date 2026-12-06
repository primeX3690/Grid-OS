# Region toggle (round 13)

`configs/region.yaml` -> `REGION: USA | EU | INDIA | GCC | NEPAL | KSA` (also `GRIDOS_REGION=EU`, `gridos region --set EU`). One switch sets the system frequency, the grid code and the regional feature flags;
a flag decides which modules are **imported** (disabled ones cost nothing at start-up) and which scenarios the master demo runs. The engine core is the same for every region.

| Region | Hz | Grid code | Features on (default preset) |
|---|---|---|---|
| USA | 60 | US-60HZ (**illustrative**, `verified: False`) | DLR, data-centre peak shaving + pulse smoothing, wildfire shut-off, OCPP charging, NERC CIP self-check, VPP, transformer thermal |
| EU | 50 | EU-SOGL | curtailment optimiser, firm/non-firm connections, OCPP, NIS2/GDPR, VPP, HVDC cross-border, data-centre DR |
| INDIA | 50 | IN-IEGC | AT&C loss, CERC DSM, refinery island, transformer thermal, DLR, VPP, curtailment |
| GCC | 50 | ME-GCC | DLR, transformer thermal, desalination, refinery island, data-centre DR, OCPP, compliance |
| NEPAL / KSA | 50 / 60 | NP-NEA / SA-60HZ | see `regionconf.PRESETS` |

Each region also carries its currency and a placeholder tariff plan (`USD/EUR/INR/AED/NPR/SAR`, `l5_intel/tariffs`): illustrative, replace with the real tariff and tax rates.

Per-feature override in the file: `features: {dlr: false}`. The file is validated (unknown region/feature, non-boolean, frequency that contradicts the region) and all problems are listed together.
Two notes on the original brief: DLR is useful in the EU too (switch it on with one line); "lighter code" is true for start-up and memory (lazy imports), not for the numerical cost of a running scenario.
**The US grid code is a placeholder**: fill band, RoCoF and UFLS stage from the applicable NERC / regional-entity standard before any compliance verdict.
