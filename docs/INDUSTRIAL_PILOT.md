# Industrial pilot

Run the dashboard on Windows from a Python environment with Grid-OS and its `api` extra installed.

```powershell
$env:GRIDOS_EDITION = "FACTORY_CAMPUS"
python -m uvicorn gridos.api.app:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/ui/`. Select one of `FACTORY_CAMPUS`, `DATACENTER_TIER4`, `POWER_GEN_IPP`, `DISCOM_UTILITY`, or `ENTERPRISE_FULL` with `GRIDOS_EDITION` or the optional `EDITION` field in `configs/region.yaml`. A deployment profile can narrow a signed licence. The three existing specialist licence names remain available. `GRIDOS_AUTH=strict` requires a viewer token for workflows and keeps the dashboard shell and health available for sign-in.

The Python installation uses setuptools. Linux deployments can build the optional extension with `maturin build --release` from `rust_core/` and install its wheel into the same Python environment.

Use `GET /health` for the effective profile and operation mode. The factory's report endpoint is `POST /api/v4/factory/backtest`, the live-input demand forecast is `POST /api/v4/factory/demand`, and the plant schedule replay is `POST /api/v4/dsm/abt`. The React workspace provides inputs and examples for the workflows licensed on the deployment.

## Operation mode

`SHADOW_READONLY` is the default. Set a top-level `operation_mode` in the TOML selected by `GRIDOS_CONFIG`, or use `GRIDOS_OPERATION_MODE`. `ADVISORY` also blocks field writes. `CLOSED_LOOP` permits the existing authorized control paths to proceed through their engineering and authentication gates. A process configured in a more restrictive mode takes precedence over an adapter's requested mode.

The banner describes the Grid-OS field-output interlock. `/health` reports `hardware_interlock_verified: false` because hardware isolation requires site evidence. For an independently enforced read-only pilot, deploy against a telemetry historian, a unidirectional feed, or a site-managed read-only gateway. Keep the pilot account read-only at the device server and prevent the pilot host from reaching control endpoints. Existing field protection continues to operate independently of Grid-OS.

Blocked actions log a `ShadowRecommendation` with the attempted action and point. A caller can attach `SimulatedImpact` to a canonical command or command-gate request. Savings use modeled kWh, rate, and avoided demand charges. Avoided outages use the difference of the supplied before and after probabilities. Unavailable estimates are recorded as null.

## Telemetry

| Connector | Input |
| --- | --- |
| `l1_twin.modbus_mfm.MfmReader` | Host, unit ID and model-specific register definition. Supports Modbus TCP and TCP-to-RTU gateways. `MfmReplay` runs without a device. |
| `l1_twin.opcua_bridge.OpcuaBridge` | OPC UA endpoint, readable PLC node IDs and their scale factors. Install the `opcua` extra for the live Python client and configure a read-only account and the server certificate. |
| `l1_twin.bacnet_client.BacnetClient` | Configured BACnet/IP host and scalar object/property IDs for UPS, BESS, PDU, CRAC, and DG supply status. Supports direct unicast, unsegmented acknowledgements. |
| `l1_twin.abt_genco.read_schedule` | 15-minute block CSV starting on IST quarter hours. `analyze_schedule` accepts plant capability and a modeled settlement class. |

Meter maps identify a particular model and register revision. Check unit scaling, word order, register offsets and firmware against the site documentation. The L&T map requires explicit site confirmation because ER300P variants differ. The telemetry API examples use simulated inputs. Voltage dip, backup energy, DG synchronization and cooling/PUE results are simulation outputs. Field transfer and sampling latency require independent measurement.

Meter references are the [Schneider Conzerv EM6400 manual](https://ckm-content.se.com/ckmContent/sfc/servlet.shepherd/document/download/0691H00000EGcIOQA1), [Elmeasure LG+ register documentation](https://support.elmeasure.com/portal/en/kb/elmeasure/hardware/lg-series/modbus-register-address), [Secure Elite 440 register map](https://www.ultratech.ind.in/downloads/Elite_440_Modbus_Mappings.iir6e3ykpy.pdf), and [L&T ER300P reference map](https://www.aggsoft.com/modbus-data-logging/larsen-toubro.htm).

## Savings report

Choose **Solar/BESS savings report** in the Factory & Campus dashboard or run the same engine from the CLI.

```powershell
python -m gridos.backtest meter.csv --utility MSEDCL --contract-kva 500 --battery-kw 180 --battery-kwh 220 --out report.html
```

Use **Print / Save as PDF** inside the report to export a PDF. The meter CSV must contain contiguous one-minute or 15-minute interval starts. Supply timestamps with an ISO 8601 offset or leave the offset off for IST. Use positive PF or supply apparent power with `kva`. `kw` is gross facility load. Optional `solar_kw` is existing on-site production and `planned_solar_kw` is incremental production included in the optimized case.

```csv
timestamp,kw,pf,solar_kw,planned_solar_kw
2026-12-01T17:45:00+05:30,510,0.92,55,20
2026-12-01T18:00:00+05:30,560,0.91,5,5
2026-12-01T18:15:00+05:30,490,0.94,0,0
```

The ToD optimizer can use a site tariff JSON with `utility`, `contract_kva`, `excess_inr_per_kva`, `demand_inr_per_kva`, `energy_basis` (`kWh` or `kVAh`), and `bands`. Each band supplies `name`, `hours`, and `inr_per_unit`, with optional `days` and `months`. Optional plan fields include `fixed_monthly_inr`, `minimum_billed_demand_fraction`, and `reference`. Provide the file through `--tariff-json` or the dashboard. Demo rates are illustrative. Published tariff references include [UPPCL tariff details](https://www.uppcl.org/uppcl/en/article/tariff-details), [MSEDCL tariff details](https://www.mahadiscom.in/en/consumer/tariff-details/) and [GERC tariff schedules](https://www.gercin.org/tariff_schedule).

For DSM replay, supply `--abt-csv` and `--generator-json`. The ABT header is `timestamp,schedule_mw,available_mw,actual_mw,frequency_hz,reference_rate_inr_kwh`. Use an explicit DSM method when the applicable seller category is supported. Python integrations pass `cerc_dsm.genco_block_payable` to `analyze_schedule` for a monetary estimate. The existing CERC model is versioned through its Second Amendment inputs and the solar X factor is a caller input from April 2026 onward. Run-of-river and storage can use `TRACK_ONLY` for deviation tracking. Check commercial assumptions against the [CERC regulation and order register](https://cercind.gov.in/Current_reg.html).

The battery optimizer uses the full historical horizon, a power limit, round-trip efficiency, and matching starting and ending state of charge. It estimates demand from the interval average of apparent import at the logged PF. The report flags partial billing periods and excludes tax, export credits, site-specific tariff provisions and the cost of installing the battery or solar. Compare the forecast alert output against actual meter capture before using it in operating procedures.
