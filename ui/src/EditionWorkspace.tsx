import { useState, type FormEvent } from "react";
import { V2Client } from "./api";

const demoAbt = "timestamp,schedule_mw,available_mw,actual_mw,frequency_hz,reference_rate_inr_kwh\n2026-12-01T08:00:00,42,60,35,49.98,4.6\n2026-12-01T08:15:00,46,60,38,49.96,4.6";

const workflows = {
  md_guard: { label: "15-minute demand guard", path: "/api/v4/factory/demand", input: { start_ist: "2026-12-01T17:00:00+05:30", kva: Array.from({ length: 15 }, (_, i) => 415 + 5 * i), contract_kva: 500 } },
  industrial_tariff: { label: "ToD tariff and power factor", path: "/api/v4/factory/tariff/MSEDCL" },
  mfm_opcua: { label: "Modbus MFM and OPC UA", path: "/api/v4/factory/metering" },
  savings_report: { label: "Solar/BESS savings report", path: "/api/v4/factory/backtest" },
  dc_transfer: { label: "Voltage dip and BESS/UPS ride-through", path: "/api/v4/datacenter/ride-through", input: { remaining_voltage_pu: 0.45, duration_ms: 8, source: "double_conversion_ups" } },
  dc_sync: { label: "DG synchronization simulation", path: "/api/v4/dg-sync" },
  cooling_coupling: { label: "Cooling peak shaving and PUE", path: "/api/v4/cooling/pue", input: { cooling_mw_th: [16, 19, 34, 30, 20], ambient_c: [28, 31, 42, 40, 34], it_mw: [8, 8, 9, 9, 8] } },
  bacnet_bms: { label: "BACnet/IP BMS telemetry", path: "/api/v4/bacnet/replay" },
  cerc_dsm: { label: "ABT schedule and DSM deviation", path: "/api/v4/dsm/abt", input: { csv: demoAbt, generator: { kind: "THERMAL", min_mw: 20, max_mw: 65, ramp_up_mw_min: 0.3, ramp_down_mw_min: 0.3, dsm_method: "GENERAL_SELLER_2024_MODEL" } } },
  genco_ramp: { label: "Hydro, thermal and solar ramping", path: "/api/v4/genco/ramp" },
  genco_bess: { label: "BESS arbitrage simulation", path: "/api/v4/genco/bess" },
  genco_protocols: { label: "IEC 61850 and SunSpec", path: "/api/v4/genco/protocols" },
  atc_theft: { label: "DTR energy audit and theft analytics", path: "/api/v4/atc/audit", input: { dtr_kwh: [32, 39, 44, 33, 36, 34], consumer_kwh: [[14, 15], [15, 16], [14, 14], [15, 15], [18, 15], [16, 15]] } },
  dtr_health: { label: "Transformer remaining useful life", path: "/api/v4/dtr/health", input: { load_pu: [0.85, 0.92, 1, 1.11, 1.02], ambient_c: [30, 31, 35, 38, 35] } },
  vvo_cvr: { label: "VVO/CVR loss reduction", path: "/api/v4/vvo/optimise", input: { loading: 0.45 } },
  cascade_guard: { label: "Cascading failure guard", path: "/traces/guard" },
  utility_protocols: { label: "DLMS and DNP3 telemetry", path: "/api/v4/utility/protocols" },
} satisfies Record<string, {label: string; path: string; input?: unknown}>;

type Workflow = keyof typeof workflows;
const names: Record<string, string> = {
  FACTORY_CAMPUS: "Factory & campus", DATACENTER_TIER4: "Tier IV data center",
  POWER_GEN_IPP: "Power generation", DISCOM_UTILITY: "Distribution utility", ENTERPRISE_FULL: "Enterprise",
};

interface Savings {
  savings_inr: number; peak_kva_shaved: number; dsm_penalties_avoided_inr: number | null;
  baseline: {cost_inr: number; peak_kva: number}; optimized: {cost_inr: number; peak_kva: number};
}

const inr = (amount: number) => new Intl.NumberFormat("en-IN", {style: "currency", currency: "INR"}).format(amount);

function downloadReport(html: string) {
  const url = URL.createObjectURL(new Blob([html], {type: "text/html;charset=utf-8"}));
  const download = document.createElement("a");
  download.href = url;
  download.download = "grid-os-savings-report.html";
  download.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function EditionWorkspace({ edition, modules, showTitle = true }: { edition: string; modules: string[]; showTitle?: boolean }) {
  const available = (Object.keys(workflows) as Workflow[]).filter((key) => modules.includes(key));
  const [selected, setSelected] = useState<Workflow | undefined>(available[0]);
  const current = selected && available.includes(selected) ? selected : available[0];
  const [client] = useState(() => new V2Client());
  const [output, setOutput] = useState<unknown>(null);
  const [report, setReport] = useState<{summary: Savings; html: string} | null>(null);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [login, setLogin] = useState(false);
  const [utility, setUtility] = useState("MSEDCL");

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
        if (!(csv instanceof File) || !csv.size) throw new Error("Choose a historical meter CSV.");
        if (csv.size > 10_000_000) throw new Error("Choose a CSV under 10 MB.");
        const config = form.get("tariff");
        const kw = form.get("battery_kw"), kwh = form.get("battery_kwh");
        if (Boolean(kw) !== Boolean(kwh)) throw new Error("Enter both BESS power and capacity.");
        input = { csv: await csv.text(), utility, contract_kva: Number(form.get("contract_kva")),
          tariff: config ? JSON.parse(String(config)) : null,
          battery: kw && kwh ? { capacity_kwh: Number(kwh), power_kw: Number(kw) } : null };
      } else if ("input" in action) {
        input = JSON.parse(String(form.get("input")));
      }
      const path = current === "industrial_tariff" ? `/api/v4/factory/tariff/${utility}` : action.path;
      const response = await client.call<{summary: Savings; html: string; detail?: unknown}>(path,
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
        setStatus("Signed in. Run the workflow to continue.");
      } else setStatus(result === "locked" ? "Account temporarily locked." : "Sign-in failed.");
    } catch {
      setStatus("Sign-in service unavailable.");
    }
  }

  if (!current) return <section className="edition-workspace"><h2>{names[edition] ?? "Grid-OS"}</h2><p>No workflows are available for this licence.</p></section>;
  const workflow = workflows[current];
  return (
    <section className="edition-workspace">
      {showTitle && <h2>{names[edition] ?? edition}</h2>}
      <nav aria-label="Edition workflows">
        {available.map((key) => <button key={key} disabled={busy} aria-pressed={key === current}
          onClick={() => { setSelected(key); setOutput(null); setReport(null); setStatus(""); }}>{workflows[key].label}</button>)}
      </nav>
      <form key={current} onSubmit={run} className="edition-form">
        {(current === "savings_report" || current === "industrial_tariff") && <label>Utility<select value={utility}
          onChange={(e) => setUtility(e.target.value)}>{["UPPCL", "MSEDCL", "GUVNL", "BESCOM"].map((u) => <option key={u}>{u}</option>)}</select></label>}
        {current === "savings_report" && <>
          <label>Historical meter CSV<input required type="file" name="csv" accept=".csv,text/csv" /></label>
          <div className="edition-fields">
            <label>Contract demand (kVA)<input name="contract_kva" required type="number" min="1" defaultValue="500" /></label>
            <label>BESS power (kW)<input name="battery_kw" type="number" min="0.01" step="any" /></label>
            <label>BESS capacity (kWh)<input name="battery_kwh" type="number" min="0.01" step="any" /></label>
          </div>
          <details><summary>Use a site tariff instead of demo rates</summary><label>Tariff JSON<textarea name="tariff" rows={5} /></label></details>
        </>}
        {"input" in workflow && <label>Scenario inputs (JSON)<textarea name="input" rows={8} defaultValue={JSON.stringify(workflow.input, null, 2)} /></label>}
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
        {report.summary.dsm_penalties_avoided_inr !== null && <p>DSM penalties avoided <strong>{inr(report.summary.dsm_penalties_avoided_inr)}</strong></p>}
        <button onClick={() => downloadReport(report.html)}>Download printable HTML report</button>
      </div>}
    </section>
  );
}
