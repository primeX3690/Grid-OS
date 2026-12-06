# Using real data and real grid codes
**Demand:** `from gridos.l5_intel.loaders import load_demand_csv` → `(hours, temp_c, load_mw, quality)`; columns `load_mw`, optional `temp_c` (see `data/templates/demand_template.csv`). Gaps are interpolated and counted. Feed the arrays to `forecast.features()` and any model in `get_model()`.
**Grid codes:** copy `data/templates/grid_code_template.json`, fill it from the operator's published code (cite clause/version in `reference`), then `load_grid_code(path)` — it registers into `GRID_CODES` so the sandbox, API and dashboard pick it up. Leave `"verified": false` until a human has checked the numbers against the source; the dashboard and reports keep flagging unverified codes.
**Network models:** `Network` reads MATPOWER-layout JSON (`bus`, `gen`, `branch`, `baseMVA`); export a utility case the same way as `tools/export_cases.py`, then call `with_derived_ratings()` only if real ratings are unavailable.

**Your two datasets live in `src/gridos/data/`:** `user_grid_spec.json` + `user_timeline.csv` (15-bus, parallel lines) and
`area_grid_spec.json` + `area_timeline.csv` (area level, capacities, derated limits, risk score). Loaders: `l1_twin/gridspec.py`,
`l1_twin/gridspec_v2.py`; editable assumptions: `grid_assumptions.json`, `grid_assumptions_v2.json`. Replace the files, re-run `gridos run cascade`
and `gridos run adequacy`.
