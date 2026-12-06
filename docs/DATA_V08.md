# Data in v0.8: what is real, what is derived, what is synthetic

Every number used by the v0.8 studies is tagged in `src/gridos/data/real/provenance.json` (generated from `l5_intel/real_data.py`; a test keeps them in sync).
Kinds: **published** (public source, URL, retrieved 2026-11-06), **derived** (computed from published numbers), **synthetic** (generated here, anchored to published numbers).
Nothing below is a licensed dataset, a utility measurement or an OEM relay file.

## 39-bus New England EHV grid (`l1_twin/ne39.py`, `cases/newengland39.json`)
| Item | Value | Origin |
|---|---|---|
| Topology, impedances | IEEE-39 / MATPOWER case39 (34 lines + 12 transformers); trunk 1-2 R 0.0035, X 0.0411, B 0.6987 pu on 100 MVA | published standard case (matches the values given) |
| Units | 10 units 250-1000 MW, 6200 MW total; slack = the 1000 MW unit at bus 39 (index 38) | your spec; kinds/inertia/governor lags assumed |
| Peak demand | 5900 MW (the standard case's 6254 MW does not fit in 6200 MW) | scaled by this project |
| Circuit ratings | 1200 / 1400 / 1600 MVA; class = smallest with worst DC N-1 flow (+8 %) <= 65 % of rating; step-ups >= 1.05 x unit MW / 0.9 pf; emergency 1.15 x, 15-min 1.30 x | your range; assignment rule in `tools/export_ne39.py` |
| Coal ramp | 1 %/min base, sweep 0.5-3 | published: IEGC 2023 >= 1 %/min; CEA flexible-operation norm >= 3 %/min (70-100 % MCR), >= 2 % (55-70 %); POSOCO: fleet declares 0.5-0.7 %/min, ~35 % of units reach 1 %; DVC 505 MW unit tested 2 %/min |
| Hydro / gas ramp | 10 / 8 %/min | your "up to 10 %/min"; gas assumed |
| Governor lag tau_g, turbine/reheater lag tau_t | 0.05-0.25 s, 0-0.5 s sweep | your ranges |

Results (all in tests): AC N-1 on all 46 branches: no violations, worst loading 59.7 % of the continuous rating, 11 branches island a unit/bus (radial step-ups and two spurs).
DC N-2 on all 1035 pairs: 473 island, 2 exceed the continuous rating (100.4 %), none the emergency rating. **The secure market clears 5900 MW with no shed on these ratings;
with the v0.7 derived ratings (1.25 x base flow) the same secure clearing sheds 1775 MW** (the artefact you saw: derived ratings carry no N-1 headroom).
Loss of the 1000 MW unit at peak: the survivors hold ~250 MW of headroom, a 700 MW shortfall; the frequency nadir is decided by headroom (primary reserve of 5 / 10 / 25 % of Pmax: nadir 48.96 / 49.14 / 49.70 Hz, UFLS 767 / 295 / 0 MW), not
by tau_g/tau_t (0.05-0.25 s and 0-0.5 s move the nadir by 0.03 Hz). The initial ROCOF is -1.01 Hz/s because the lost unit takes its 23.3 s of inertia with it (3.8 s left). Restoration after the loss with 25 % headroom: 21.8 / 10.9 / 5.5 / 3.7 min at coal ramp 0.5 / 1 / 2 / 3 %/min.

## Regional demand (`l5_intel/real_data.py`)
Published anchors: India record peak 260.45 GW (19 May 2026, 15:40), non-solar peak 247.21 GW (22:29), winter peak 245.4 GW, 524 GW installed; Nepal monsoon peak 3,248 MW (27 Jul 2026),
operating capacity 3,740 MW, exports 600-800 MW, dry-season daily peaks 2,083-2,629 MW; ENTSO-E Continental Europe reference incident 3,000 MW, FCR full in 30 s at +-200 mHz, +-10 mHz
dead band, 800 mHz max instantaneous deviation, ~19,500 MW/Hz; GCCIA 1,800 MW back-to-back HVDC, per-country interconnectors, "two peaks and two minima per day".
Synthetic: the hourly shapes (gaussian bumps; India's evening shoulder is calibrated so non-solar peak / peak = 0.949 exactly), seasonal multipliers (India Jan = 245.4/260.45, Nepal from the
published daily peaks, GCC/ENTSO-E assumed), growth and AR(1) noise. `load_csv_profile` replaces them with real telemetry. The ENTSO-E Transparency downloads and Grid-India NLDC 15-minute files
need an account/licence and were not reachable from the build sandbox.

## Protection (`l1_twin/distance_relay.py`, OEL in `l1_twin/machine.py`)
Zone 1 80 % instantaneous (20 ms), Zone 2 120 % at 300 ms, mho or quadrilateral, optional POTT (45 ms): your settings, consistent with published ERPC/CEA practice (Z1 80 %, Z2 120 % at 0.3-0.5 s, Z3
0.8-1.0 s). OEL: I^2 t = K, 1.15 pu continuous, 1.5 pu for 10 s, K = 9.275 pu^2 s. Findings: Zone 1 clears the middle 60 % of every line at both ends and the two 20 % end zones take 300 ms (POTT: 45 ms);
with 0.3 |Z| of fault resistance a mho misses 99.9 % of faults, a quadrilateral 5 %; 14 Zone-2 overreach conflicts on 9 lines need t2 = 0.45 s (CTI 150 ms = breaker 60 + reset 30 + safety 60 ms); no load encroachment at the stated ratings.
These are *typical* published settings applied to the standard case, not the settings of any real relay: those come from the utility's relay setting sheets (see V08.md).

## Long timeline and risk score (`sim/long_timeline.py`)
3 years, hourly (26,280 h): demand profile x forced outages (two-state Markov chains; FOR/MTTR assumed 8 %/60 h coal, 5 %/30 h gas, 3 %/24 h hydro) x physics label (UFLS shed after the loss of
the largest online unit from `ne39.frequency_response`). Fit on years 1-2, test on year 3: the 7-point v0.7 calibration (k 19.5, u0 0.866) ranks hours well (AUC 0.996) but is biased high (MAE 0.134);
a refit on the long data gives MAE 0.036 (k 30, u0 0.915); adding the N-1 reserve as a second feature gives Brier 0.007 against 0.166 for a constant. The labels are model output, not observed cascades.

## Article 6.2 (`l3_packets/article6.py`)
Verified 2026-11-06: Gold Standard and Verra launched a consolidated Article 6.2 corresponding-adjustment dataset and calculation tool on 20 Aug 2026 for **host-country 2026 BTRs**, covering only credits
registered under those two standards. It is a reporting aid, not an API that a power-packet ledger can feed; GRID-OS therefore keeps its own ITMO/CA ledger (authorisation, first transfer, use, single-use
serials, host add / acquirer subtract conserved) and can reconcile its host CAs against a CSV exported from that tool. Emission factors in the module are placeholders.


## The benchmark parameter set (v0.8 second round) — what was applied and what does not match
| Item | Applied | Note |
|---|---|---|
| Dynamics | base 100 MVA; H 4.0-5.0 s (mean 4.5) on nine units, 23.3 s on the bus-39 equivalent unit; D 0.01-0.05 pu; T'd0 6-8 s (`ne39.UNITS`, `machine_for_unit`) | which unit gets which value inside the ranges is this project's choice |
| System frequency | 50 Hz (India) or 60 Hz (US), `TripSettings.for_system`, `[system] freq_hz` | thresholds follow the system frequency |
| Trips | f > 50.5 / 60.5 Hz, f < 49.2 / 59.2 Hz (first UFLS stage), V > 1.10 pu after 0.16 s, V < 0.85 pu after 2.0 s | **labelled "IEEE 1547" in the request: 1547 is a 60 Hz DER interconnection standard, so these are generic limits here**; frequency trip delay 0.2 s is an assumption |
| Demand | double peak: off-peak 0.45-0.55 (00-05), morning 0.85-0.95 (08-11), mid-day 0.70 (12-16), evening 1.00 (18-22); `real_data.double_peak_day`, `anchored_profile` | **does not match 2026 all-India net demand**: the published record (260.45 GW) was at 15:40, in the solar hours; keep `india` for studies meant to reproduce 2026 |
| Opal-RT | OP5330 / OP5340 (and GTAO), +-10 V, 16-bit over 20 V (LSB 305 uV), saturation tracking per channel | `verified=False`: not checked against the datasheet of the fitted card |
| Emissions | 0.71 kg CO2/kWh all-India grid, 0.00 renewable; reconciliation CSV/JSON with fingerprint + hash chain; header map for a registry's column names | the registry's real export format was not available: the header map is yours to fill in `[ledger.registry_header_map]` |

## Real data a deployment brings (`l5_intel/data_ingest.py`, `gridos data-check`, templates in `data/templates/`)
No real India/Nepal unit data, utility ratings, relay setting sheets, licensed telemetry, Letters of Authorisation, official emission factors or disturbance records exist in this repository or could be
obtained here. What exists instead is the complete path for them: a template per kind (rows flagged EXAMPLE-SYNTHETIC; every loader warns while they are present), a validator that reports errors and
warnings (ranges, units, duplicates, ordering of zones/times/ratings, gaps, outliers, stuck sensors, future-dated authorisations, factors above 1.3 kg/kWh), and the applier/study that uses the file:
units -> `apply_units`; ratings -> `apply_line_ratings` + `n1_headroom_report` (the diagnosis for N-1-less ratings); relay sheets -> `audit_relay_settings` (Zone-2 time conflicts, load encroachment, ends without
settings); telemetry -> cleaned series + median day profile vs the double-peak anchor; authorisation -> `Authorization`; emission factors -> kg/kWh dict with a warning for every unofficial one;
disturbance record -> `validate_disturbance` (nadir, time to nadir, ROCOF, final frequency, RMSE against limits) and calibration of H, headroom, damping and lag **with identifiability** (a parameter the record does
not respond to is reported as such: headroom that never binds cannot be fitted). The calibration recovers H within 10 %, lag within 30 % and damping within 25 % from a noisy synthetic record. Until a real record is
used, the frequency model is checked only against the published ENTSO-E reference incident (3000 MW, 19,500 MW/Hz): the quasi-steady deviation comes out at 153.8 mHz as the standard's characteristic says, the
nadir (260 mHz at H = 5 s, which is an assumed inertia) stays inside the 800 mHz instantaneous limit.

## N-2, earth faults, UC at scale, cascade on the 39-bus grid
AC N-2 (562 non-islanding pairs of 1035, parallel): one pair does not converge ((9,10), voltage collapse) and two more breach 0.90 pu; none exceeds a continuous rating (worst 93.6 %). The two pairs the DC screen flagged
at 100.4 % are **not** confirmed by AC, and the three AC problems are voltage problems the DC screen cannot see. Earth faults (zero sequence: lines 3 x Z1, YNd step-ups, YNyn autotransformers): with residual compensation k0 the
ground-distance reach error is 0.16 %; without it the relay under-reaches 66 % on average and leaves 47 % of the faults to no zone; with 0.3 |Z| fault resistance a mho sees 98 % of nothing fast, a quad covers it; mutual
coupling is not modelled. UC: IEEE-118 with 54 units and 32 periods did not finish as one MILP in 900 s on a shared core; the rolling horizon (window 16, step 8) solved it in 267 s with no ramp violation, no shed and exact
balance, and a window 8 / step 4 on 16 periods takes seconds (`gridos run uc118`). Cascade simulator on the 39-bus grid (46 branches + 10 units): N-1-sized ratings -> 0 cascades in 56 events (lost load only from
radial units/spurs, worst 800 MW from the 1000 MW unit at peak); v0.7-style derived ratings -> 48 of 56 cascade (mean lost load 1315 MW, worst 5900 MW = total blackout) and **the guard is not a cure: it helps in 6
cases and makes 9 worse**; 75 % derating survives, 60 % derating cascades in 18.
