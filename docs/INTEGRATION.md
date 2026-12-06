# Integrating a utility SCADA / EMS: clean API, engine and dashboard separated (round 13)

```
dashboard (browser)  --HTTP-->  adapters (gridos/api/*)  -->  service (gridos/service.py)  -->  engine (l1..l5, sim, ...)
SCADA / EMS gateway  --HTTP-->  adapters                       (the engine never imports the adapters or the dashboard)
```
`tests/test_architecture`-style checks live in `tests/test_service_architecture.py`: no module outside `gridos/api` imports `gridos.api` or a web framework (except the CLI that starts the server,
the fuzz targets and the demo launcher), `service.py` and the stdlib server import no web framework, the dashboard page only uses `fetch`.

## The contract (JSON, version `/v1`)
| Call | Meaning |
|---|---|
| `GET /v1/health` | liveness (no auth) |
| `GET /v1/catalog` | version, region, grid code, features, scenarios |
| `POST /v1/measurements` `{"points":[{"quantity":"frequency","sensor":"pmu1","value":50.01,"ts":1.7e9,"unit":"Hz"}]}` | validated, de-duplicated, voted; returns accepted/rejected + the supervisor decision. `sensor:"__reference__"` supplies an independent estimate. `quantity`: `frequency` (Hz), `voltage_pu` (supervised from its first reading) |
| `GET /v1/status` | mode NORMAL/DEGRADED/SAFE, trusted values, reasons, allowed actions, counters, gate-log integrity |
| `GET /v1/events?count=N&interval=S` | server-sent events: `status` every S seconds |
| `POST /v1/link` `{"up":false}` | tell the service the control-centre link state |
| `POST /v1/command` `{"envelope":{...signed...},"cosign":{...}}` | zero-trust gate (Ed25519, replay window, role, rate, two-person for breaker/isolate), then the mode policy. Returns `release:true/false`: **the service never actuates**; the integrator forwards a released command |
| `POST /v1/scenario/<name>` | run a whitelisted simulation, JSON summary |

Security defaults: deny by default (no trust registry -> every command refused); loopback only unless `GRIDOS_API_TOKEN` is set; Bearer token compared in constant time; 1 MB body limit; engine faults return
`500 internal error` without a traceback. **No TLS in this adapter**: terminate TLS in the utility's reverse proxy / VPN. The FastAPI dashboard API (`gridos serve`, users, roles, WebSocket stream) is unchanged.

Run: `python -m gridos.api.stdlib_server --port 8081` and `python examples/scada_client.py http://127.0.0.1:8081`. A utility that wants OPC UA, IEC 104 or a message bus wraps the same five service methods
(`catalog`, `ingest`, `status`, `command`, `run_scenario`); the existing IEC 104/DNP3/Modbus adapters in `l1_twin/` already map onto the same point model.
Not built: WebSocket in the stdlib adapter (server-sent events instead; the FastAPI app has the WebSocket), TLS, OPC UA.
