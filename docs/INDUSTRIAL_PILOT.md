# Industrial pilot

Run the dashboard on Windows from a Python environment with Grid-OS and its `api` extra installed. This example starts the one-second factory replay with a prefilled virtual 15-minute demand window.

```powershell
$env:GRIDOS_EDITION = "FACTORY_CAMPUS"
$env:GRIDOS_PILOT_CONFIG = "configs/pilots/factory-replay.json"
python -m uvicorn gridos.api.app:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080/ui/`. For a data center replay, set `GRIDOS_EDITION=DATACENTER_TIER4` and use `configs/pilots/datacenter-replay.json`. Select `FACTORY_CAMPUS`, `DATACENTER_TIER4`, `SOLAR_WIND_IPP`, `DISCOM_UTILITY`, `POWER_GEN_IPP`, or `ENTERPRISE_FULL` with `GRIDOS_EDITION` or the optional `EDITION` field in `configs/region.yaml`. A deployment profile can narrow a signed licence. Configured sources must belong to that edition. Live sources require `GRIDOS_AUTH=strict`. Set up a viewer account with the existing user-management workflow and keep passwords in environment variables or deployment secrets.

The Python installation uses setuptools. Install the optional live connector packages with `python -m pip install -e ".[api,field,opcua]"`. The OPC UA extra selects a compatible asyncua release for Python 3.14. Linux deployments can build the optional extension with `maturin build --release` from `rust_core/` and install its wheel into the same Python environment. [asyncua releases](https://github.com/FreeOpcUa/opcua-asyncio/releases)

Use `GET /health` for the effective profile and operation mode. The factory's report endpoint is `POST /api/v4/factory/backtest`, the live-input demand forecast is `POST /api/v4/factory/demand`, and the plant schedule replay is `POST /api/v4/dsm/abt`. The React workspace provides inputs and examples for the workflows licensed on the deployment.

## Operation mode

`SHADOW_READONLY` is the default. Set a top-level `operation_mode` in the TOML selected by `GRIDOS_CONFIG`, or use `GRIDOS_OPERATION_MODE`. `ADVISORY` also blocks field writes. `CLOSED_LOOP` permits the existing authorized control paths to proceed through their engineering and authentication gates. A process configured in a more restrictive mode takes precedence over an adapter's requested mode.

The banner describes the Grid-OS field-output interlock. `/health` reports `hardware_interlock_verified: false` because hardware isolation requires site evidence. For an independently enforced read-only pilot, deploy against a telemetry historian, a unidirectional feed, or a site-managed read-only gateway. Keep the pilot account read-only at the device server and prevent the pilot host from reaching control endpoints. Existing field protection continues to operate independently of Grid-OS.

Blocked actions log a `ShadowActionRecommendation` with the attempted action and point. A caller can attach `SimulatedImpact` to a canonical command or command-gate request. Savings use modeled kWh, rate, and avoided demand charges. Avoided outages use the difference of the supplied before and after probabilities. Unavailable estimates are recorded as null. The pilot collector starts only in `SHADOW_READONLY`.

## Telemetry

| Connector | Input |
| --- | --- |
| `l1_twin.modbus_mfm.MfmReader` and `MfmRtuReader` | TCP host or Windows serial port, one configured Modbus unit and a model-specific register map. The pilot defaults to one-second polling. Install the `field` extra for Python RS485 serial support. |
| `l1_twin.opcua_bridge.OpcuaBridge` | Subscribe to configured OPC UA PLC nodes and preserve their source timestamps and quality. Install the `opcua` extra and configure a read-only account and the server certificate. |
| `l1_twin.bacnet_client.BacnetClient` | Configured BACnet/IP host and scalar object/property IDs for UPS, BESS, PDU, CRAC, and DG supply status. Supports direct unicast, unsegmented acknowledgements. |
| `l1_twin.abt_genco.read_schedule` | 15-minute block CSV starting on IST quarter hours. `analyze_schedule` accepts plant capability and a modeled settlement class. |

Meter maps identify particular models and register revisions. Confirm unit scaling, word order, register offsets and firmware against the actual meter. The L&T ER300P reference includes cumulative active import and requires site confirmation. To read cumulative kVAh on a variant that supports it, supply the documented site register using a `registers` override. The data center ride-through workflow accepts `voltage_trace_pu` and `sample_spacing_ms` from a field recorder and flags truncated or insufficiently resolved dips. The backup energy and transfer response remain modeled. Use field transfer records for a latency assessment. Routine BACnet polling supplies BMS status at its configured cadence.

Configure live sources in the JSON file selected by `GRIDOS_PILOT_CONFIG`. Take settings from the meter or controller documentation and the site controls team. For RS485, a source may be configured as follows.

```json
{
  "sources": [
    {
      "name": "Main incomer",
      "kind": "mfm_rtu",
      "model": "ELMEASURE_LG_PLUS_5310",
      "port": "COM3",
      "unit": 1,
      "baudrate": 9600,
      "parity": "E",
      "stopbits": 1,
      "interval_s": 1,
      "demand": {
        "contract_kva": 500,
        "warning_fraction": 0.9,
        "flexible_loads": [{"name": "Chiller-2", "kva": 45}]
      }
    }
  ]
}
```

Set an optional site-verified `excess_inr_per_kva` for an estimated avoided penalty. The collector integrates timestamped kW and kVA over the previous 15 minutes and resets after a telemetry gap. A real meter must fill the window before an alert can appear. The UI and `GET /api/v4/factory/demand/live` expose both alert text and structured JSON for a customer-owned webhook or messaging integration.

Other live sources use the same `sources` array.

| Source kind | Site settings |
| --- | --- |
| `mfm_tcp` | `host`, TCP `port`, `model`, `unit`, and optionally `demand`. |
| `opcua` | `endpoint`, `points` with `point`, `node_id` and optional `scale`, and optional `security`, `username` and `password_env`. |
| `bacnet` | `host`, optional UDP `port`, and `points` with `point`, `object_type`, `instance` and optional `property_id` and `scale`. |
| `sunspec` | `host`, optional `port`, `unit` and `base` for live model discovery and electrical readings from SunSpec inverter models 101–103. |
| `utility_snapshot` | Local JSON `path` fed by an authorized IEC 61850, DNP3, or DLMS gateway. Supply `{"points":[{"point":"feeder.kw","value":12.4,"ts":1796119200,"quality":"good"}]}` with current Unix epoch seconds. Active polling of those three protocols belongs to the gateway. |

The Solar/Wind edition accepts ABT schedule CSVs for solar or wind, 15-minute plant readings or a site weather-to-power forecast, and OCPP/IEEE 2030.5 telemetry from a gateway or exported frames. It uses the repository's existing plant and settlement models.

The Data Center cooling workflow accepts a short one-minute or 15-minute CSV with `timestamp,cooling_mw_th,ambient_c,it_mw` and reports the modeled cooling peak and PUE. The DISCOM audit accepts `dtr_kwh,consumer_1_kwh,consumer_2_kwh,...` at one configured interval. These workflows use the existing cooling and DTR engines. The factory bill and ROI workflow is scoped separately.

Meter references are the [Schneider Conzerv EM6400 manual](https://ckm-content.se.com/ckmContent/sfc/servlet.shepherd/document/download/0691H00000EGcIOQA1), [Elmeasure LG+ register documentation](https://support.elmeasure.com/portal/en/kb/elmeasure/hardware/lg-series/modbus-register-address), [Secure Elite 440 register map](https://www.ultratech.ind.in/downloads/Elite_440_Modbus_Mappings.iir6e3ykpy.pdf), and [L&T ER300P reference map](https://www.aggsoft.com/modbus-data-logging/larsen-toubro.htm).

## Savings report

Choose **Solar/BESS savings report** in the Factory & Campus dashboard or run the same engine from the CLI.

```powershell
python -m gridos.backtest meter.csv --utility MSEDCL --contract-kva 500 --battery-kw 180 --battery-kwh 220 --capital-inr 2400000 --annual-opex-inr 60000 --out report.html --pdf-out report.pdf
```

The UI offers direct HTML and PDF downloads. Use `--sample factory` or `--sample data_center` in place of a file for one synthetic month. The meter CSV must contain contiguous one-minute or 15-minute interval starts, up to 527,040 rows. Supply ISO 8601 timestamps with an offset or leave the offset off for IST. Use positive PF or supply apparent power with `kva`. `kw` is gross facility load. Optional `solar_kw` is existing on-site production and `planned_solar_kw` is incremental production included in the optimized case.

The report uses the modeled savings of a complete 12-month replay for the annual result. Other complete-month samples produce a labeled annualized estimate. Partial-month files show period savings. First-year ROI uses modeled annual bill savings less annual OPEX divided by project CAPEX.

```csv
timestamp,kw,pf,solar_kw,planned_solar_kw
2026-12-01T17:45:00+05:30,510,0.92,55,20
2026-12-01T18:00:00+05:30,560,0.91,5,5
2026-12-01T18:15:00+05:30,490,0.94,0,0
```

The ToD optimizer can use a site tariff JSON with `utility`, `contract_kva`, `excess_inr_per_kva`, `demand_inr_per_kva`, `energy_basis` (`kWh` or `kVAh`), and `bands`. Each band supplies `name`, `hours`, and `inr_per_unit`, with optional `days` and `months`. Optional plan fields include `fixed_monthly_inr`, `minimum_billed_demand_fraction`, and `reference`. Provide the file through `--tariff-json` or the dashboard. Demo rates are illustrative. Published tariff references include [UPPCL tariff details](https://www.uppcl.org/uppcl/en/article/tariff-details), [MSEDCL tariff details](https://www.mahadiscom.in/en/consumer/tariff-details/) and [GERC tariff schedules](https://www.gercin.org/tariff_schedule).

For DSM replay, supply `--abt-csv` and `--generator-json`. The ABT header is `timestamp,schedule_mw,available_mw,actual_mw,frequency_hz,reference_rate_inr_kwh`. Use an explicit DSM method when the applicable seller category is supported. Python integrations pass `cerc_dsm.genco_block_payable` to `analyze_schedule` for a monetary estimate. The existing CERC model is versioned through its Second Amendment inputs and the solar X factor is a caller input from April 2026 onward. Run-of-river and storage can use `TRACK_ONLY` for deviation tracking. Check commercial assumptions against the [CERC regulation and order register](https://cercind.gov.in/Current_reg.html).

The tariff JSON can include `pf_slabs`, for example `[{"minimum_pf":0,"energy_adjustment_pct":4},{"minimum_pf":0.9,"energy_adjustment_pct":0},{"minimum_pf":0.98,"energy_adjustment_pct":-1}]`. The greatest matching threshold applies to monthly energy charges. Positive percentages are penalties and negative percentages are incentives. These example figures are illustrative. For tariffs with PF slabs, the engine compares the energy-and-demand-optimized dispatch with the feasible solar-only case after applying PF adjustments.

The battery optimizer uses historical data, a power limit, round-trip efficiency, and matching starting and ending state of charge. Replays above 10,000 intervals solve one month at a time, with the terminal charge constraint applied monthly. It estimates apparent import at the logged PF. The report flags partial billing periods and excludes taxes, export credits, and tariff provisions beyond configured rates. Compare live alerts against the actual revenue meter before relying on the estimates.
