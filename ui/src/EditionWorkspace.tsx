import { useEffect, useState, type FormEvent } from "react";
import { V2Client } from "./api";

const demoAbt = "timestamp,schedule_mw,available_mw,actual_mw,frequency_hz,reference_rate_inr_kwh\n2026-12-01T08:00:00,42,60,35,49.98,4.6\n2026-12-01T08:15:00,46,60,38,49.96,4.6";

const workflows = {
  md_guard: { label: "15-minute demand guard", path: "/api/v4/factory/demand", live: "/api/v4/factory/demand/live", input: { start_ist: "2026-12-01T17:00:00+05:30", kva: Array.from({ length: 15 }, (_, i) => 415 + 5 * i), contract_kva: 500 } },
  industrial_tariff: { label: "ToD tariff and power factor", path: "/api/v4/factory/tariff/MSEDCL" },
  mfm_opcua: { label: "Modbus MFM and OPC UA", path: "/api/v4/factory/metering", live: "/api/v4/factory/metering/live" },
  savings_report: { label: "Solar/BESS savings report", path: "/api/v4/factory/backtest" },
  dc_transfer: { label: "Voltage dip and BESS/UPS ride-through", path: "/api/v4/datacenter/ride-through", input: { remaining_voltage_pu: 0.45, duration_ms: 8, source: "double_conversion_ups" } },
  dc_sync: { label: "DG synchronization simulation", path: "/api/v4/dg-sync" },
  cooling_coupling: { label: "Cooling peak shaving and PUE", path: "/api/v4/cooling/pue", input: { cooling_mw_th: [16, 19, 34, 30, 20], ambient_c: [28, 31, 42, 40, 34], it_mw: [8, 8, 9, 9, 8] } },
  bacnet_bms: { label: "BACnet/IP BMS telemetry", path: "/api/v4/bacnet/replay", live: "/api/v4/bacnet/live" },
  cerc_dsm: { label: "ABT schedule and DSM deviation", path: "/api/v4/dsm/abt", input: { csv: demoAbt, generator: { kind: "THERMAL", min_mw: 20, max_mw: 65, ramp_up_mw_min: 0.3, ramp_down_mw_min: 0.3, dsm_method: "GENERAL_SELLER_2024_MODEL" } } },
  genco_ramp: { label: "Hydro, thermal and solar ramping", path: "/api/v4/genco/ramp" },
  genco_bess: { label: "BESS arbitrage simulation", path: "/api/v4/genco/bess" },
  genco_protocols: { label: "IEC 61850 and SunSpec", path: "/api/v4/genco/protocols" },
  renewable_ramp: { label: "15-minute solar and wind ramp forecast", path: "/api/v4/renewables/ramp",
    input: { measured_mw: [24, 26, 30, 35, 41], capacity_mw: 65, ramp_limit_mw_min: 0.4 } },
  sunspec: { label: "SunSpec inverter telemetry", path: "/api/v4/sunspec/telemetry", live: "/api/v4/sunspec/live" },
  ocpp_ev: { label: "OCPP charger telemetry", path: "/api/v4/ev/telemetry", input: {
    frame: JSON.stringify([2, "demo-meter", "MeterValues", {connectorId: 1, meterValue: [{timestamp: "2026-12-01T10:00:00Z", sampledValue: [{value: "4200", measurand: "Power.Active.Import", unit: "W"}]}]}]),
  } },
  ieee2030_5: { label: "IEEE 2030.5 DER telemetry", path: "/api/v4/ieee2030-5/telemetry", input: {
    frame: '<DERStatus xmlns="urn:ieee:std:2030.5:ns"><readingTime>1796119200</readingTime></DERStatus>',
  } },
  atc_theft: { label: "DTR energy audit and theft analytics", path: "/api/v4/atc/audit", input: { dtr_kwh: [32, 39, 44, 33, 36, 34], consumer_kwh: [[14, 15], [15, 16], [14, 14], [15, 15], [18, 15], [16, 15]] } },
  dtr_health: { label: "Transformer remaining useful life", path: "/api/v4/dtr/health", input: { load_pu: [0.85, 0.92, 1, 1.11, 1.02], ambient_c: [30, 31, 35, 38, 35] } },
  vvo_cvr: { label: "VVO/CVR loss reduction", path: "/api/v4/vvo/optimise", input: { loading: 0.45 } },
  cascade_guard: { label: "Cascading failure guard", path: "/traces/guard" },
  utility_protocols: { label: "IEC 61850, DNP3 and DLMS telemetry", path: "/api/v4/utility/protocols", live: "/api/v4/utility/protocols/live" },
} satisfies Record<string, {label: string; path: string; input?: unknown; live?: string}>;

type Workflow = keyof typeof workflows;
const names: Record<string, string> = {
  FACTORY_CAMPUS: "Factory & campus", DATACENTER_TIER4: "Tier IV data center",
  POWER_GEN_IPP: "Power generation", SOLAR_WIND_IPP: "Solar, wind & EV charging", DISCOM_UTILITY: "Distribution utility", ENTERPRISE_FULL: "Enterprise",
};

interface Savings {
  savings_inr: number; peak_kva_shaved: number; dsm_penalties_avoided_inr: number | null;
  annual_savings_inr: number | null; annual_basis: string | null;
  sample_profile?: string;
  investment: { first_year_roi_pct: number; simple_payback_years: number | null } | null;
  baseline: {cost_inr: number; peak_kva: number}; optimized: {cost_inr: number; peak_kva: number};
}

const inr = (amount: number) => new Intl.NumberFormat("en-IN", {style: "currency", currency: "INR"}).format(amount);

function downloadReport(contents: BlobPart, type: string, extension: string) {
  const url = URL.createObjectURL(new Blob([contents], {type}));
  const download = document.createElement("a");
  download.href = url;
  download.download = `grid-os-savings-report.${extension}`;
  download.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

interface LiveSource {
  name: string; connected: boolean; replay: boolean; error: string;
  samples: { point: string; value: number | boolean; quality: string; source: string; ts: number }[];
  demand: { demand_kva: number | null; demand_kw: number | null; window_seconds: number;
    contract_kva: number; alert: { message: string; severity: string } | null } | null;
}

function LiveTelemetry({ sources, demandOnly }: { sources: LiveSource[]; demandOnly: boolean }) {
  if (!sources.length) return <p>No pilot source configured for this workflow.</p>;
  return <div aria-label="Pilot telemetry">{sources.map((s) => <article className="pilot-source" key={s.name}>
    <h3>{s.name}</h3>
    <p>{s.replay ? "Replay" : "Site telemetry"} · {s.connected ? "Receiving" : s.error || "Waiting for data"}</p>
    {s.demand && <>
      {s.demand.demand_kva === null ? <p>Demand window filling · {Math.floor(s.demand.window_seconds)} of 900 seconds</p> :
        <p><strong>{s.demand.demand_kva.toFixed(1)} kVA</strong> / {s.demand.contract_kva} kVA contract · {s.demand.demand_kw?.toFixed(1)} kW</p>}
      {s.demand.alert && <div className="pilot-alert" aria-live="polite">
        <strong>{s.demand.alert.severity === "projected_breach" ? "Projected demand breach" : "Approaching contract demand"}</strong>
        <p>{s.demand.alert.message}</p>
        <details><summary>Alert payload for webhook or messaging</summary><pre>{JSON.stringify(s.demand.alert, null, 2)}</pre></details>
      </div>}
    </>}
    {!demandOnly && s.samples.length > 0 && <table><thead><tr><th>Point</th><th>Value</th><th>Quality</th></tr></thead>
      <tbody>{s.samples.map((row) => <tr key={row.point}><th scope="row">{row.point}</th>
        <td>{typeof row.value === "number" ? row.value.toLocaleString("en-IN", { maximumFractionDigits: 3 }) : String(row.value)}</td>
        <td>{row.quality}</td></tr>)}</tbody></table>}
  </article>)}</div>;
}

export function EditionWorkspace({ edition, modules, showTitle = true }: { edition: string; modules: string[]; showTitle?: boolean }) {
  const available = (Object.keys(workflows) as Workflow[]).filter((key) => modules.includes(key));
  const [selected, setSelected] = useState<Workflow | undefined>(available[0]);
  const current = selected && available.includes(selected) ? selected : available[0];
  const [client] = useState(() => new V2Client());
  const [output, setOutput] = useState<unknown>(null);
  const [report, setReport] = useState<{summary: Savings; html: string; pdf_base64: string} | null>(null);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [login, setLogin] = useState(false);
  const [utility, setUtility] = useState("MSEDCL");
  const [sample, setSample] = useState("");
  const [sources, setSources] = useState<LiveSource[]>([]);
  const [session, setSession] = useState(0);
  const workflow: { label: string; path: string; input?: unknown; live?: string } | null = current ? workflows[current] : null;
  const livePath = workflow?.live;

  useEffect(() => {
    setSources([]);
    if (!livePath) return;
    let active = true;
    let timer: number | undefined;
    async function poll() {
      try {
        const response = await client.call<{sources: LiveSource[]}>(livePath!);
        if (!active) return;
        if (response.status === 401) {
          setLogin(true);
          return;
        }
        setSources(response.ok && response.body ? response.body.sources : []);
      } catch {
        if (!active) return;
        setSources([]);
      }
      if (active) timer = window.setTimeout(poll, 1000);
    }
    void poll();
    return () => { active = false; window.clearTimeout(timer); };
  }, [client, livePath, session]);

  async function run(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!current || busy) return;
    const form = new FormData(e.currentTarget);
    const action = workflows[current];
    setBusy(true);
    setStatus("");
    setOutput(null);
    setReport(null);
    try {
      let input: unknown;
      if (current === "savings_report") {
        const csv = form.get("csv");
        if (!sample && (!(csv instanceof File) || !csv.size)) throw new Error("Choose a historical meter CSV.");
        if (csv instanceof File && csv.size > 55_000_000) throw new Error("Choose a CSV under 55 MB.");
        const config = form.get("tariff");
        const kw = form.get("battery_kw"), kwh = form.get("battery_kwh");
        if (Boolean(kw) !== Boolean(kwh)) throw new Error("Enter both BESS power and capacity.");
        const capital = form.get("capital_inr"), opex = form.get("annual_opex_inr");
        input = { csv: !sample && csv instanceof File ? await csv.text() : null, sample: sample || null,
          utility, contract_kva: Number(form.get("contract_kva")),
          tariff: config ? JSON.parse(String(config)) : null,
          project_costs: capital ? { capital_inr: Number(capital), annual_opex_inr: Number(opex || 0) } : null,
          battery: kw && kwh ? { capacity_kwh: Number(kwh), power_kw: Number(kw) } : null };
      } else if ("input" in action) {
        input = JSON.parse(String(form.get("input")));
        const csv = form.get("workflow_csv");
        if (csv instanceof File && csv.size) {
          if (csv.size > 2_000_000) throw new Error("Choose a CSV under 2 MB.");
          const csvText = await csv.text();
          input = current === "atc_theft" ? {csv: csvText, dt_h: Number(form.get("dt_h"))} : { ...(input as object), csv: csvText };
        }
      }
      const dtr = form.get("workflow_csv");
      let path = current === "industrial_tariff" ? `/api/v4/factory/tariff/${utility}` : action.path;
      if (current === "atc_theft" && dtr instanceof File && dtr.size) path = "/api/v4/atc/audit-csv";
      const response = await client.call<{summary: Savings; html: string; pdf_base64: string; detail?: unknown}>(path,
        input === undefined ? {} : { method: "POST", body: JSON.stringify(input) });
      if (response.status === 401) {
        setLogin(true);
        throw new Error("Sign in to run this workflow.");
      }
      if (!response.ok || !response.body) {
        const detail = response.body?.detail;
        throw new Error(typeof detail === "string" ? detail : `Request failed (HTTP ${response.status}).`);
      }
      if (current === "savings_report") setReport(response.body);
      else setOutput(response.body);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  }

  async function signIn(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    try {
      const result = await client.login(String(form.get("username")), String(form.get("password")));
      if (result === "ok") {
        setLogin(false);
        setSession((v) => v + 1);
        setStatus("Signed in. Run the workflow to continue.");
      } else setStatus(result === "locked" ? "Account temporarily locked." : "Sign-in failed.");
    } catch {
      setStatus("Sign-in service unavailable.");
    }
  }

  if (!current || !workflow) return <section className="edition-workspace"><h2>{names[edition] ?? "Grid-OS"}</h2><p>No workflows are available for this licence.</p></section>;
  const scenario = current === "cerc_dsm" && edition === "SOLAR_WIND_IPP"
    ? { ...workflows.cerc_dsm.input, generator: { ...workflows.cerc_dsm.input.generator, kind: "WIND", min_mw: 0, dsm_method: "TRACK_ONLY" } }
    : workflow.input;
  return (
    <section className="edition-workspace">
      {showTitle && <h2>{names[edition] ?? edition}</h2>}
      <nav aria-label="Edition workflows">
        {available.map((key) => <button key={key} disabled={busy} aria-pressed={key === current}
          onClick={() => { setSelected(key); setOutput(null); setReport(null); setStatus(""); }}>{workflows[key].label}</button>)}
      </nav>
      {livePath && <LiveTelemetry sources={sources} demandOnly={current === "md_guard"} />}
      <form key={current} onSubmit={run} className="edition-form">
        {(current === "savings_report" || current === "industrial_tariff") && <label>Utility<select value={utility}
          onChange={(e) => setUtility(e.target.value)}>{["UPPCL", "MSEDCL", "GUVNL", "BESCOM"].map((u) => <option key={u}>{u}</option>)}</select></label>}
        {current === "savings_report" && <>
          <label>Load profile<select value={sample} onChange={(e) => setSample(e.target.value)}>
            <option value="">Upload a meter CSV</option><option value="factory">Sample factory</option><option value="data_center">Sample data center</option>
          </select></label>
          {!sample && <label>Historical meter CSV<input required type="file" name="csv" accept=".csv,text/csv" /></label>}
          <div className="edition-fields">
            <label>Contract demand (kVA)<input name="contract_kva" required type="number" min="1" defaultValue="500" /></label>
            <label>BESS power (kW)<input name="battery_kw" type="number" min="0.01" step="any" /></label>
            <label>BESS capacity (kWh)<input name="battery_kwh" type="number" min="0.01" step="any" /></label>
            <label>Project CAPEX (INR)<input name="capital_inr" type="number" min="1" /></label>
            <label>Annual OPEX (INR)<input name="annual_opex_inr" type="number" min="0" /></label>
          </div>
          <details><summary>Use a site tariff instead of demo rates</summary><label>Tariff JSON<textarea name="tariff" rows={5} /></label></details>
        </>}
        {current === "cerc_dsm" && <label>ABT schedule CSV<input type="file" name="workflow_csv" accept=".csv,text/csv" /></label>}
        {current === "cooling_coupling" && <label>Cooling and IT load CSV<input type="file" name="workflow_csv" accept=".csv,text/csv" /></label>}
        {current === "atc_theft" && <div className="edition-fields">
          <label>DTR energy CSV<input type="file" name="workflow_csv" accept=".csv,text/csv" /></label>
          <label>Interval (hours)<input type="number" name="dt_h" min="0.001" step="any" defaultValue="0.25" /></label>
        </div>}
        {scenario != null && <label>Scenario inputs (JSON)<textarea name="input" rows={8} defaultValue={JSON.stringify(scenario, null, 2)} /></label>}
        <button type="submit" disabled={busy}>{busy ? "Running…" : current === "savings_report" ? "Generate savings report" : "Run workflow"}</button>
      </form>
      {login && <form onSubmit={signIn} className="edition-fields">
        <label>Username<input name="username" autoComplete="username" required /></label>
        <label>Password<input type="password" name="password" autoComplete="current-password" required /></label>
        <button type="submit">Sign in</button>
      </form>}
      {status && <p role="status">{status}</p>}
      {output !== null && <pre aria-label="Workflow results">{JSON.stringify(output, null, 2)}</pre>}
      {report && <div className="edition-report">
        <table><caption>Before-vs-After Savings Report</caption><thead><tr><th scope="col">Metric</th><th scope="col">Baseline</th><th scope="col">Optimized</th></tr></thead>
          <tbody><tr><th scope="row">Modeled bill</th><td>{inr(report.summary.baseline.cost_inr)}</td><td>{inr(report.summary.optimized.cost_inr)}</td></tr>
          <tr><th scope="row">Peak demand</th><td>{report.summary.baseline.peak_kva.toFixed(2)} kVA</td><td>{report.summary.optimized.peak_kva.toFixed(2)} kVA</td></tr></tbody>
        </table>
        <p>Modeled savings <strong>{inr(report.summary.savings_inr)}</strong> · Peak shaved <strong>{report.summary.peak_kva_shaved.toFixed(2)} kVA</strong></p>
        {report.summary.sample_profile && <p>Built-in synthetic {report.summary.sample_profile.replace("_", " ")} profile</p>}
        {report.summary.annual_savings_inr !== null && <p>Modeled savings per year <strong>{inr(report.summary.annual_savings_inr)}</strong> · {report.summary.annual_basis}</p>}
        {report.summary.investment && <p>First-year ROI <strong>{report.summary.investment.first_year_roi_pct.toFixed(2)}%</strong>
          {report.summary.investment.simple_payback_years !== null && <> · Payback {report.summary.investment.simple_payback_years} years</>}</p>}
        {report.summary.dsm_penalties_avoided_inr !== null && <p>DSM penalties avoided <strong>{inr(report.summary.dsm_penalties_avoided_inr)}</strong></p>}
        <div className="edition-fields">
          <button onClick={() => downloadReport(Uint8Array.from(atob(report.pdf_base64), (c) => c.charCodeAt(0)), "application/pdf", "pdf")}>Download PDF report</button>
          <button onClick={() => downloadReport(report.html, "text/html;charset=utf-8", "html")}>Download HTML report</button>
        </div>
      </div>}
    </section>
  );
}
