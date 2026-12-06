# Frozen cascade demo — "Line A fails → Line B overloads → GRID-OS stops it at step 3"

Inputs: the user's grid spec (`src/gridos/data/user_grid_spec.json`) and timeline (`user_timeline.csv`). Run: `gridos run cascade`.

| Step | What happens | Where it is tested |
|---|---|---|
| 1 | Line A (L1-6) fails at t = 1.8 s | `test_with_grid_os_the_cascade_is_stopped_at_step_3` |
| 2 | Its flow lands on Line B (L2-7): ≈140 % > 125 % → the 0.5 s breaker timer starts | same |
| 3 | GRID-OS acts ≤ 0.3 s later: HVDC re-dispatch if available, else the *minimum* priority-ordered shed (critical never) | `..._shedding_is_minimal_...`, `test_hvdc_assist_...` |
| – | Without automation Line B trips at 2.3 s and the north zone (278 MW) blacks out | `test_without_automation_...` |
| – | Edge guard needs no comms; the centralised variant works over a 30 %-loss link but fails when the control path is down | `test_central_automation_...` |
| – | Loads are restored after Line A returns | `test_loads_are_restored_...` |
| – | The classifier labels all 7 CSV rows exactly; the simulated timeline gives the same status sequence | `test_user_csv_statuses_...`, `test_simulated_timeline_...` |

**Assumptions and one finding you must know.** The spec contains no generation, intra-area wiring or reactive data, so
`grid_assumptions.json` supplies them (editable). **With the nameplate thermal limits (500/450/300/600 MVA) no line can ever
overload at the CSV loads — the worst line reaches ~43 %.** The demo therefore applies `stress_derate = 0.30` to every limit
(emergency/ambient derating). `derate=1.0` reproduces nameplate: no cascade (tested). If your real limits are lower, edit the JSON.
The CSV's 160 MW shed in Area 1 is a *result* in your file; here the shed amount is computed (56–112 MW depending on timing).

## Sensitivity to the assumptions (`gridos run cascade-sweep`)
| North-zone local generation | Post-contingency Line B flow (spike loads) | Line B limit below which the cascade starts |
|---|---|---|
| 90 MW (default) | 195 MVA | 156 MVA (derate 0.347 of 450) |
| 60 MW | see sweep output | see sweep output |
| 40 MW | 247 MVA | 197 MVA (derate 0.439) |
For every combination tested, no-automation cascades exactly when the derate is below the critical value, and GRID-OS stops it with 0 trips
(`test_sensitivity_sweep_...`). Do not set north-zone generation to 0 — the frequency model collapses a zone with no source at t=0.

## Correction: what "derating 0.30" means (your newer file settles it)
My first demo treated `0.30` as a **multiplier** (limits x0.30, a 70 % reduction). Your newer area-level file shows the intended meaning:
`derating_factor_assumption: 0.30` with 800 -> 560 MW and 400 -> 280 MW is a **30 % reduction (x0.70)**. With x0.70 the first grid
(L1-6/L2-7/...) does **not** cascade (tested: `test_the_users_stated_30_percent_derating...`). The first demo remains valid only as a
harsher stress case; the area-level data below is the consistent dataset.

## Your area-level data (`gridos run adequacy`, files `area_grid_spec.json`, `area_timeline.csv`, `grid_assumptions_v2.json`)
What the data itself says (`gridspec_v2.adequacy_report`):
* Derating is consistent: every derated figure = normal x 0.70 (checked, mismatches are reported).
* **No line ever exceeds its derated limit**: worst is L1-2 at 82 % (t = 2.5 s, caused by the 360 MW shed in Area 1 exporting power).
* **Reserve, not lines, is the problem**: total demand 1770 MW vs 1820 MW derated capacity at t = 2.0 s = 50 MW reserve, less than one
  140 MW unit (200 MW nameplate x 0.70) — the only N-1-insecure sample.
* Your `cascade_risk_score` is tracked by a logistic of capacity utilisation (k 19.5, u0 0.866; corr 0.95, MAE 0.077 — a calibration on 7
  points, not a validation). The worst miss is t = 2.5 s: your score stays 0.40 although utilisation fell to 0.79.

Scenario (`sim/adequacy_demo.py`): demand replays your CSV (held after 2 s), generation follows demand, AGC/governors/UFLS/generator
protection active; at t = 2.0 s the central hub loses its largest unit (assumption — your data names no trigger).
| | no automation | GRID-OS adequacy guard |
|---|---|---|
| frequency nadir | 48.93 Hz | 49.63 Hz |
| load shed | 354 MW blind UFLS (3 stages, all areas) | 276 MW priority-ordered, critical protected, no UFLS stage |
| first action | after the unit is lost | 1.72 s — before the unit is lost |
| your reference CSV | – | 360 MW shed in Area 1 |
**Sensitivity (important):** your demand ramp (+430 MW in 2 s) can only be followed by a fast fleet. With a 5 s turbine lag the ramp alone
forces 354 MW of UFLS and GRID-OS cannot prevent it (546 MW UFLS even with the guard); at 2 s lag the guard removes all UFLS; at 1 s
(the default assumption) the ramp alone causes none. Ramp rates and unit sizes are not in your data — supply them to replace
`grid_assumptions_v2.json`.
