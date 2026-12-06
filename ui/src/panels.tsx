import { tx } from "./i18n";
import { useState } from "react";
import { BarChart, Card, Kpis, Legend, LineChart, Loaded, Swatch } from "./components";
import { orZero } from "./chart";
import { useFetch } from "./hooks";
import type * as T from "./types";

const z = (a: T.Num[]): number[] => a.map(orZero);
const Ol = ({ steps }: { steps: T.Step[] }) => (
  <ol className="steps">
    {steps.map((x) => (
      <li key={x.step}><b>Step {x.step}</b> t={x.t ?? "–"} s · {x.name} — {x.detail}</li>
    ))}
  </ol>
);
type P = { active?: string };

/* ---- demo acts (panels ① – ⑧, ids match /demo/script `panel`) ------------------------------------------------------------------ */
export function OpsPanel({ active }: P) {
  const s = useFetch<T.Ops>("/traces/ops");
  return (
    <Card id="p_ops" active={active === "p_ops"} title="① Operations overview — normal state">
      <Loaded s={s}>{(d) => {
        const keys = Object.keys(d.loading);
        const cols = ["--acc", "--warn", "--mut", "--ok"];
        return (<>
          <Kpis items={[[`${d.f_now.toFixed(2)} Hz`, "system frequency", "ok"], [`${d.max_loading} %`, "max line loading"], ...d.names.map((n): [string, string] => [`${d.loads[n]} MW`, n.replace(/_/g, " ")])]} />
          <LineChart label={tx("line loading")} x={d.t} series={keys.map((k, i) => ({ y: z(d.loading[k] ?? []), color: cols[i % 4] as string }))} opts={{ ymin: 0, ymax: 140, hline: 125 }} />
          <Legend>line loading % of (derated) thermal limit — all four lines secure</Legend>
        </>);
      }}</Loaded>
    </Card>
  );
}

export function CosimPanel({ active }: P) {
  const s = useFetch<T.Cosim>("/traces/cosim");
  return (
    <Card id="p_cosim" active={active === "p_cosim"} title="② Co-simulation exchange & communications failure">
      <Loaded s={s}>{(d) => {
        const st = d.stats, c = d.comms_down;
        return (<>
          <Kpis items={[[`${st.delivered}/${d.steps}`, "steps delivered exactly once, in order", st.exactly_once_in_order ? "ok" : "bad"], [st.retransmissions, "retransmissions"], [st.duplicates_dropped, "duplicates dropped"],
            [st.corrupt_rejected, "corrupt frames rejected"], [`${Math.max(...d.latency_s).toFixed(2)} s`, "worst latency (< 0.5 s window)"], [st.gaps.length, "desync gaps", st.gaps.length ? "bad" : "ok"]]} />
          <LineChart label={tx("exchange latency")} x={d.latency_s.map((_, i) => i)} series={[{ y: d.latency_s, color: "--acc" }]} opts={{ ymin: 0, ymax: 0.6, hline: 0.5 }} />
          <Legend>per-step delivery latency (s) — exchange window is 0.5 s</Legend>
          <Legend>
            {d.ns3 && <>Real <b>ns-3</b> link (25 ms, 30 % loss): {d.ns3.stats.delivered}/40 steps exactly once. Central automation trips: {Object.entries(d.ns3.central_trips).map(([k, v]) => <span key={k}>{k} loss → <b className={v ? "bad" : "ok"}>{v}</b> · </span>)}edge guard on any link: <b className="ok">{d.ns3.edge_trips_any_link}</b><br /></>}
            Control path <b>{tx("down")}</b> during the cascade: edge guard → <b className="ok">{c.edge_trips} trips, {c.edge_lost_mw} MW lost</b> · central-only → <b className="bad">{c.central_trips} trip, {c.central_lost_mw} MW lost</b>
          </Legend>
        </>);
      }}</Loaded>
    </Card>
  );
}

const L4 = [["L2-7", "--warn"], ["L1-6", "--acc"], ["L6-11", "--mut"], ["L10-15", "--ok"]] as const;
const lines = (loading: Record<string, T.Num[]>, names: readonly (readonly [string, string])[]) => names.map(([k, c]) => ({ y: z(loading[k] ?? []), color: c }));

export function CascadePanel({ active }: P) {
  const s = useFetch<T.Cascade>("/traces/cascade");
  return (
    <Card id="p_cascade" active={active === "p_cascade"} title="③ Cascade start — no automation">
      <Loaded s={s}>{(d) => (<>
        <Kpis items={[[`${d.trips.length} trip`, "Line B breaker", "bad"], [`${d.lost_mw} MW`, "load lost (north zone)", "bad"], [`${Object.values(d.areas).filter((v) => !v).length} zone`, "blacked out", "bad"]]} />
        <LineChart label={tx("line loading, no automation")} x={d.t} series={lines(d.loading, L4)} opts={{ ymin: 0, ymax: 300, hline: 125 }} />
        <Legend><Swatch color="--warn" />Line B (L2-7)<Swatch color="--acc" />Line A (L1-6)<Swatch color="--mut" />L6-11<Swatch color="--ok" />L10-15 · dashed = 125 % trip level</Legend>
        <Ol steps={d.steps} />
      </>)}</Loaded>
    </Card>
  );
}

export function GuardPanel({ active }: P) {
  const s = useFetch<T.Guard>("/traces/guard");
  return (
    <Card id="p_guard" active={active === "p_guard"} title="④ GRID-OS stops the cascade at step 3">
      <Loaded s={s}>{({ edge: e, hvdc: h }) => (<>
        <Kpis items={[[`${e.trips.length} trips`, "with GRID-OS", "ok"], [`${e.lost_mw} MW`, "load lost", "ok"], [`${e.shed_mw} MW`, "minimum shed (critical protected)"], [`${e.margin_s} s`, "margin before breaker"], [`${h.shed_mw} MW`, "shed when HVDC is available", "ok"]]} />
        <LineChart label={tx("line loading with GRID-OS")} x={e.t} series={lines(e.loading, L4.slice(0, 2))} opts={{ ymin: 0, ymax: 300, hline: 125 }} />
        <Legend><Swatch color="--warn" />Line B (L2-7)<Swatch color="--acc" />Line A (L1-6) · dashed = 125 % trip level</Legend>
        <Ol steps={e.steps} />
      </>)}</Loaded>
    </Card>
  );
}

export function VoltagePanel({ active }: P) {
  const s = useFetch<T.VoltageHvdc>("/traces/voltage-hvdc");
  return (
    <Card id="p_vh" active={active === "p_vh"} title="⑤ Voltage control & over-excitation limiter timing">
      <Loaded s={s}>{(d) => (<>
        <Kpis items={[[`${d.worst_off} pu`, "worst voltage, no control", "bad"], [`${d.worst_on} pu`, "worst voltage, OLTC+shunts", "ok"], [`${d.tap_moves} / ${d.shunt_switchings}`, "tap steps / shunt switchings"], [d.avr_limit_events, "AVR reactive-limit events"]]} />
        <LineChart label={tx("minimum bus voltage")} x={d.t} series={[{ y: z(d.vmin_off), color: "--warn" }, { y: z(d.vmin_on), color: "--ok" }, { y: z(d.vmin_oel), color: "--acc" }]} opts={{ ymin: 0.6, ymax: 1.0 }} />
        <Legend><Swatch color="--warn" />no control<Swatch color="--ok" />OLTC + shunts<Swatch color="--acc" />+ inverse-time OEL (min bus voltage, pu)</Legend>
        <Legend>Over-excitation limiter: voltage held at <b>{d.v_oel_early} pu</b> (vs {d.v_base_early}) until it acts at t≈{Math.min(...d.oel_active_t)} s, then runback to <b className="bad">{d.v_oel_after} pu</b></Legend>
      </>)}</Loaded>
    </Card>
  );
}

export function HvdcPanel({ active }: P) {
  const s = useFetch<T.HvdcTraces>("/traces/hvdc");
  return (
    <Card id="p_hvdc" active={active === "p_hvdc"} title="⑥ HVDC support & DC-line transients">
      <Loaded s={s}>{(d) => {
        const n = d.nadir_hz, f = d.cases.dc_fault, a = d.cases.ac_dip;
        return (<>
          <Kpis items={[[`${n.const} Hz`, "weak-area nadir, constant power", "bad"], [`${n.support} Hz`, "frequency support", "ok"], [`${n.epc} Hz`, "emergency power control", "ok"], [`${n.fault} Hz`, "DC fault at the nadir", "bad"], [`${d.p_during_fault_mw} MW`, "link power during the fault"]]} />
          <LineChart label={tx("HVDC link power through a DC fault")} x={f.t} series={[{ y: z(f.p_b), color: "--warn" }]} opts={{ ymin: -130, ymax: 130 }} />
          <Legend><Swatch color="--warn" />DC pole-to-pole fault: link power (MW)<Swatch color="--acc" />AC dip at inverter</Legend>
          <LineChart label={tx("DC voltage through an AC dip")} x={a.t} series={[{ y: a.v_b.map((v) => v ?? 1), color: "--acc" }]} opts={{ ymin: 0.8, ymax: 1.2, hline: 1.0 }} />
          <Legend>top: link power through a DC fault (blocked in 0.2 ms, restart after 0.15 s) · bottom: DC voltage through a 0.2 s AC dip to 0.5 pu (peak {Math.max(...z(a.v_b)).toFixed(2)} pu, no block)</Legend>
        </>);
      }}</Loaded>
    </Card>
  );
}

export function ProtectionPanel({ active }: P) {
  const s = useFetch<T.Protection>("/traces/protection");
  return (
    <Card id="p_prot" active={active === "p_prot"} title="⑦ Generator protection & load-shedding coordination">
      <Loaded s={s}>{(d) => {
        const a = d.with_ufls, b = d.without_ufls;
        return (<>
          <Kpis items={[[a.blackout ? "BLACKOUT" : "survives", "with UFLS first", a.blackout ? "bad" : "ok"], [`${a.gen_trips.length} trips`, "generator protection", "ok"], [`${a.shed_mw} MW`, "shed by UFLS"],
            [b.blackout ? "BLACKOUT" : "survives", "without UFLS", b.blackout ? "bad" : "ok"], [`${b.gen_trips.length} trips`, "machines on under-frequency", "bad"]]} />
          <LineChart label={tx("frequency with and without UFLS")} x={d.t} series={[{ y: z(b.f), color: "--warn" }, { y: z(a.f), color: "--ok" }]} opts={{ ymin: 44, ymax: 50.5, hline: 47.5 }} />
          <Legend><Swatch color="--ok" />with UFLS ladder<Swatch color="--warn" />without (machines trip at 47.5 Hz)</Legend>
          <Legend>dashed = 47.5 Hz machine under-frequency trip. Settings are illustrative defaults.</Legend>
        </>);
      }}</Loaded>
    </Card>
  );
}

const StatusTable = ({ rows, head }: { rows: T.ReplayRow[]; head: [string, string, string, string] }) => (
  <table>
    <thead><tr>{head.map((h) => <th key={h}>{h}</th>)}</tr></thead>
    <tbody>{rows.map((r) => <tr key={r.t}><td>{r.t}</td><td>{r.loads.join(" / ")}</td><td>{r.f}</td><td>{r.status}</td></tr>)}</tbody>
  </table>
);

export function ReplayPanel({ active }: P) {
  const r = useFetch<T.Replay>("/traces/replay");
  const a = useFetch<T.Adequacy>("/traces/adequacy");
  return (
    <Card id="p_replay" active={active === "p_replay"} title="⑧ Stabilized — your two datasets">
      <Loaded s={r}>{(d) => (<>
        <Kpis items={[[d.same_sequence ? "identical" : "DIFFERENT", "status sequence vs reference CSV", d.same_sequence ? "ok" : "bad"], [d.classifier_matches_csv ? "7/7" : "no", "CSV rows labelled correctly", d.classifier_matches_csv ? "ok" : "bad"]]} />
        <StatusTable rows={d.reference} head={["t (s)", "area loads MW", "Hz", "reference"]} /><br />
        <StatusTable rows={d.simulated} head={["t (s)", "simulated loads MW", "Hz", "simulated status"]} />
      </>)}</Loaded>
      <hr style={{ borderColor: "var(--line)" }} />
      <Loaded s={a}>{(d) => {
        const n = d.none, g = d.grid_os;
        return (<>
          <Kpis items={[[d.derating.implied_multiplier, "derating multiplier implied by your file (30 % reduction)"], [`${d.max_line_pct} %`, "max line loading in your data (limits never exceeded)", "ok"], [`${d.insecure_at.join(",")} s`, "only N-1-insecure sample (50 MW reserve)", "bad"],
            [`${g.nadir_hz} vs ${n.nadir_hz} Hz`, "nadir GRID-OS vs none", "ok"], [`${g.guard_mw} MW`, "GRID-OS shed (reference 360 MW)"], [`${n.ufls_mw} MW`, "blind UFLS shed without it", "bad"]]} />
          <LineChart label={tx("area-2 frequency")} x={d.t} series={[{ y: z(d.f_none), color: "--warn" }, { y: z(d.f_gos), color: "--ok" }]} opts={{ ymin: 48.5, ymax: 50.3, hline: 50 }} />
          <Legend><Swatch color="--warn" />no automation<Swatch color="--ok" />GRID-OS adequacy guard (area-2 frequency, unit lost at 2 s)</Legend>
          <Legend>Risk-score calibration on your column: corr {d.risk_model.corr}, MAE {d.risk_model.mae}; worst miss at t={d.risk_model.worst_miss.t} s (your score stays 0.40 after the shed). GRID-OS acted at {g.first_action_s} s, before the unit trip.</Legend>
          <table>
            <thead><tr><th>{tx("turbine lag (s)")}</th><th>{tx("data ramp alone: UFLS MW")}</th><th>{tx("unit loss, none: UFLS MW")}</th><th>GRID-OS: guard MW</th></tr></thead>
            <tbody>{d.sensitivity.map((r) => <tr key={r.turbine_lag_s}><td>{r.turbine_lag_s}</td><td>{r.ramp_alone_ufls_mw}</td><td>{r.none_ufls_mw}</td><td>{r.grid_os_guard_mw}</td></tr>)}</tbody>
          </table>
        </>);
      }}</Loaded>
    </Card>
  );
}

/* ---- general panels ------------------------------------------------------------------------------------------------------------ */
export function InertiaPanel() {
  const s = useFetch<T.SyntheticInertia>("/traces/synthetic-inertia");
  return (
    <Card title={tx("Synthetic inertia — loss of 40 MW unit")}>
      <Loaded s={s}>{(d) => {
        const n = Math.max(1, d.t.findIndex((v) => v > 30));
        return (<>
          <Kpis items={[[`${d.nadir_off.toFixed(2)} Hz`, "nadir without", "bad"], [`${d.nadir_on.toFixed(2)} Hz`, "nadir GRID-OS", "ok"], [`${d.rocof_off.toFixed(1)} → ${d.rocof_on.toFixed(1)}`, "RoCoF Hz/s"]]} />
          <LineChart label={tx("frequency after unit loss")} x={d.t.slice(0, n)} series={[{ y: d.f_off.slice(0, n), color: "--warn" }, { y: d.f_on.slice(0, n), color: "--ok" }]} opts={{ ymin: 47.8, ymax: 50.4, hline: 50 }} />
          <Legend><Swatch color="--warn" />without<Swatch color="--ok" />GRID-OS</Legend>
        </>);
      }}</Loaded>
    </Card>
  );
}

export function NetworkDownPanel() {
  const s = useFetch<T.NetworkDown>("/traces/network-down");
  return (
    <Card title={tx("Total network outage — autonomous edge")}>
      <Loaded s={s}>{(d) => (<>
        <Kpis items={[[d.blackout_avoided ? "avoided" : "BLACKOUT", "blackout", d.blackout_avoided ? "ok" : "bad"], [`${d.nadir.toFixed(2)} Hz`, "nadir"], [`${d.final.toFixed(2)} Hz`, "recovered (no comms)"], [d.ufls.length, "local shed actions"]]} />
        <LineChart label={tx("frequency during network outage")} x={d.t} series={[{ y: d.f, color: "--acc" }]} opts={{ ymin: 48.5, ymax: 50.4, hline: 50 }} />
      </>)}</Loaded>
    </Card>
  );
}

export function BlackStartPanel() {
  const s = useFetch<T.BlackStart>("/traces/black-start");
  return (
    <Card title={tx("Autonomous black start")}>
      <Loaded s={s}>{(d) => (<>
        <Kpis items={[[d.completed ? "restored" : "FAILED", "240 MW area", d.completed ? "ok" : "bad"], [`${(d.duration_s / 60).toFixed(1)} min`, "duration"], [d.events.length, "autonomous steps"]]} />
        <LineChart label={tx("black start")} x={d.t} series={[{ y: d.load, color: "--acc" }, { y: d.f.map((v) => (v - 48) * 100), color: "--ok" }]} opts={{ ymin: 0, ymax: 260 }} />
        <Legend><Swatch color="--acc" />restored load (MW)<Swatch color="--ok" />frequency (scaled)</Legend>
      </>)}</Loaded>
    </Card>
  );
}

const PT: Record<string, [number, number]> = { IN: [330, 60], NP: [330, 150], EU: [70, 40], UAE: [200, 185], KSA: [70, 150] };
export function CrossBorderPanel() {
  const s = useFetch<T.CrossBorder>("/traces/cross-border");
  return (
    <Card title={tx("Cross-border energy packets (50↔60 Hz via HVDC)")}>
      <Loaded s={s}>{(d) => (<>
        <Kpis items={[[d.routes.length, "routes"], [`${d.loss_mw} MW`, "conversion/line losses"], [`${d.avoided_t} t`, "CO₂ avoided / 15 min"], [d.carbon_txs_on_ledger, "carbon txs on every DAG ledger", d.chain_ok ? "ok" : "bad"]]} />
        <svg viewBox="0 0 400 230" role="img" aria-label="cross-border routes">
          {d.routes.map((r, i) => {
            const a = PT[r.path[0] ?? ""], b = PT[r.path[r.path.length - 1] ?? ""];
            if (!a || !b) return null;
            return (<g key={i}>
              <line x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="var(--acc)" strokeWidth={1 + r.sent / 400} opacity=".85" />
              <text x={(a[0] + b[0]) / 2} y={(a[1] + b[1]) / 2 - 4} fill="var(--fg)" fontSize="10" textAnchor="middle">{Math.round(r.sent)} MW</text>
            </g>);
          })}
          {Object.entries(PT).map(([n, [x, y]]) => {
            const a = d.areas[n];
            if (!a) return null;
            return (<g key={n}>
              <circle cx={x} cy={y} r="22" fill={a.import_mw >= 0 ? "var(--warn)" : "var(--ok)"} />
              <text x={x} y={y - 1} textAnchor="middle" fontSize="11" fontWeight="700" fill="#000">{n}</text>
              <text x={x} y={y + 11} textAnchor="middle" fontSize="9" fill="#000">{a.f_nom} Hz</text>
            </g>);
          })}
        </svg>
      </>)}</Loaded>
    </Card>
  );
}

export function CyberPanel() {
  const s = useFetch<T.CyberAttack>("/traces/cyber-attack");
  return (
    <Card title={tx("Cyber / EMP / partition resilience (DAG mesh)")}>
      <Loaded s={s}>{(d) => {
        const p = d.partition;
        return (<>
          <Kpis items={[[`${d.detected_at_s[d.forger] ?? "–"} s`, "forged node quarantined"], [`${d.detected_at_s[d.liar] ?? "–"} s`, "false-data node quarantined"], [d.wrongly_quarantined.length, "honest nodes wrongly cut", d.wrongly_quarantined.length ? "bad" : "ok"],
            [`${d.connectivity * 100}%`, "connected after EMP loss"], [p.converged_after_heal ? "converged" : "DIVERGED", "ledgers after partition heal", p.converged_after_heal ? "ok" : "bad"]]} />
          <Legend>Partition test: {p.links_cut} links cut, replicas diverged={String(p.diverged_during_split)}, {p.txs_reconciled} txs reconciled after healing. Mesh traffic: {d.stats.sent} sent, {d.stats.dropped} dropped (jamming), {d.stats.rejected} rejected.</Legend>
        </>);
      }}</Loaded>
    </Card>
  );
}

export function PowerFlowPanel() {
  const [c, setC] = useState("ieee118");
  const s = useFetch<T.PowerFlow>(`/powerflow/${c}`);
  return (
    <Card title={<>Bus-level power flow <select aria-label="case" value={c} onChange={(e) => setC(e.target.value)}>{["ieee14", "ieee30", "ieee118", "ieee300"].map((x) => <option key={x}>{x}</option>)}</select></>}>
      <Loaded s={s}>{(d) => {
        const n = d.n_minus_1;
        return (<>
          <Kpis items={[[d.buses, "buses"], [d.iterations, "NR iterations"], [`${d.min_vm} / ${d.max_vm}`, "min / max V (pu)"], [`${d.loss_mw} MW`, "losses"],
            [`${n.secure}/${n.secure + n.violation + n.islanding + n.diverged}`, `N-1 secure (islanding ${n.islanding})`], [`${d.margin.secure_k}×`, "secure load margin"]]} />
          <BarChart label={tx("bus voltages")} y={d.vm} ymin={Math.min(0.85, d.min_vm)} ymax={Math.max(1.1, d.max_vm)} />
          <Legend>bus voltage magnitude (pu)</Legend>
        </>);
      }}</Loaded>
    </Card>
  );
}

export function ScalePanel() {
  const [n, setN] = useState("1000000");
  const [run, setRun] = useState(0);
  const s = useFetch<T.ScaleBench>(`/scale/benchmark?n=${n}&r=${run}`);
  return (
    <Card title={<>Scale proof <select aria-label="meters" value={n} onChange={(e) => setN(e.target.value)}><option value="200000">200k</option><option value="1000000">1M</option><option value="2000000">2M</option></select> <button onClick={() => setRun((r) => r + 1)}>run</button></>}>
      <Loaded s={s}>{(d) => (<>
        <Kpis items={[[`${(d.meters / 1e6).toFixed(1)} M`, "meters"], [`${(d.meters_per_second / 1e6).toFixed(0)} M/s`, "meters processed"], [`${d.fleet_step_ms} ms`, "fleet step (1 process)"], [`${d.edge_shard_step_ms} ms`, "per edge device"],
          [`${d.central_merge_ms} ms`, "central merge"], [`${d.anomaly_recall * 100}%`, "spoofed meters caught"]]} />
        <Legend>Exact aggregation: {String(d.aggregation_exact)} · false positives: {d.anomaly_false_positives} · memory {d.memory_mb} MB</Legend>
      </>)}</Loaded>
    </Card>
  );
}

export function CoupledPanel() {
  const s = useFetch<T.Coupled>("/traces/coupled");
  return (
    <Card title={tx("Coupled grid — frequency twin ↔ IEEE-30 power flow")}>
      <Loaded s={s}>{({ secure: a, stressed: b }) => {
        const trips = b.events.filter((e) => e[1] === "TRIP").length;
        const dark = Object.entries(b.energized).filter(([, v]) => !v).map(([k]) => k).join(",") || "none";
        return (<>
          <Kpis items={[[a.events.length ? "TRIPS" : "secure", "normal ratings (+50% surge)", a.events.length ? "bad" : "ok"], [`${trips} trips`, "tight ratings (+150% surge)", "bad"], [`${b.lost_load_mw.toFixed(0)} MW`, "load lost to islanding"], [dark, "blacked-out zones"]]} />
          <LineChart label={tx("coupled frequency")} x={a.t} series={[{ y: a.f1, color: "--ok" }, { y: b.f1, color: "--warn" }, { y: b.f0, color: "--acc" }]} opts={{ ymin: 48, ymax: 50.5, hline: 50 }} />
          <Legend><Swatch color="--ok" />Z1 secure ratings<Swatch color="--warn" />Z1 stressed (cascade)<Swatch color="--acc" />Z0 stressed</Legend>
          <Legend>{b.events.slice(0, 3).map((e) => `t=${e[0]}s ${e[1]} ${e[2]}`).join(" · ")}</Legend>
        </>);
      }}</Loaded>
    </Card>
  );
}

export function CommsPanel() {
  const s = useFetch<T.Comms>("/comms");
  return (
    <Card title={tx("Meter communications under loss")}>
      <Loaded s={s}>{(d) => {
        const p = d.poll, a = d.aggregate.find((r) => r.loss === 0.2);
        return (<>
          <Kpis items={[[`${(p.read_success * 100).toFixed(1)}%`, "reads succeed (10% loss, retries)"], [p.corrupt_frames_rejected, "corrupted frames rejected (CRC-16)"], [p.corrupt_accepted, "corrupted accepted", p.corrupt_accepted ? "bad" : "ok"]]} />
          {a && <Legend>Aggregate error at 20% lost reads: <b>{a.raw_error_pct}%</b> counting zeros vs <b className="ok">{a.estimated_error_pct}%</b> with baseline estimation (DLMS-style HDLC framing, not full COSEM).</Legend>}
        </>);
      }}</Loaded>
    </Card>
  );
}

export function SandboxPanel() {
  const s = useFetch<T.SandboxRow[]>("/sandbox/compare");
  return (
    <Card wide title={tx("Regulatory sandbox — same incident, each national grid code")}>
      <Loaded s={s}>{(rows) => (<>
        <table>
          <thead><tr><th>{tx("Grid code")}</th><th>Hz</th><th>{tx("nadir")}</th><th>{tx("max dev")}</th><th>{tx("RoCoF")}</th><th>% in band</th><th>{tx("result")}</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.code}><td>{r.code}</td><td>{r.f_nom}</td><td>{r.nadir_hz}</td><td>{r.max_dev_hz}</td><td>{r.max_rocof}</td><td>{r.pct_in_band}</td>
              <td className={r.compliant ? "ok" : "bad"}>{r.compliant ? "compliant" : `violates: ${r.violations.join("; ")}`}</td></tr>
          ))}</tbody>
        </table>
        <Legend>Grid-code values are illustrative (verified=false) — load operator-published codes before any regulatory claim.</Legend>
      </>)}</Loaded>
    </Card>
  );
}
