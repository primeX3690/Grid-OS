import { useEffect, useState } from "react";
import { CURRENCIES, LOCALES, applyLocale, setActiveLocale, formatMoney, parseLocale, t, type Currency, type Locale } from "./i18n";
import { useFetch } from "./hooks";
import type { DemoScript, Health } from "./types";
import { BlackStartPanel, CascadePanel, CommsPanel, CoupledPanel, CosimPanel, CrossBorderPanel, CyberPanel, GuardPanel, HvdcPanel, InertiaPanel, NetworkDownPanel, OpsPanel,
  PowerFlowPanel, ProtectionPanel, ReplayPanel, SandboxPanel, ScalePanel, VoltagePanel } from "./panels";
import { V2Panel } from "./V2Panel";
import { SubstationSLD } from "./SubstationSLD";
import { Gate, LicenseProvider, filterActs, useLicense } from "./license";
import { EditionWorkspace } from "./EditionWorkspace";

function DemoBar({ script, active, setActive, loc }: { script: DemoScript; active: number; setActive: (i: number) => void; loc: Locale }) {
  const [showVideo, setShowVideo] = useState(false);
  const A = script.acts;
  const play = () => {
    if (script.video) { setShowVideo(true); return; }
    let i = 0; setActive(0);
    const timer = setInterval(() => { i++; if (i >= A.length) { clearInterval(timer); return; } setActive(i); }, 4000);
  };
  const onTime = (e: React.SyntheticEvent<HTMLVideoElement>) => {
    const v = e.currentTarget, k = 120 / (v.duration || 120);
    const i = A.findIndex((a) => v.currentTime * k >= a.start && v.currentTime * k < a.end);
    if (i >= 0 && i !== active) setActive(i);
  };
  const cur = A[active];
  return (
    <div id="demobar">
      <b>{t(loc, "demoMode")}</b>
      <span>{A.map((a, i) => <button key={a.id} className={i === active ? "on" : ""} onClick={() => setActive(i)}>{a.id}</button>)}</span>
      <button onClick={play}>{t(loc, "play")}</button>
      {showVideo && <video controls autoPlay src="/demo/video" style={{ maxWidth: 280 }} onTimeUpdate={onTime} />}
      <div id="narr">{cur ? `${cur.title} — ${cur.narration}` : t(loc, "pick")}</div>
    </div>
  );
}

export default function App() {
  const health = useFetch<Health>("/health");
  const info = health.state === "ready" ? health.data : null;
  const profile = info?.edition_profile;
  const workbench = health.state === "ready" && (profile?.full_workbench ?? true);
  const script = useFetch<DemoScript>(workbench ? "/demo/script" : null);
  const [active, setActive] = useState(0);
  const [loc, setLoc] = useState<Locale>(() => parseLocale(typeof localStorage !== "undefined" ? localStorage.getItem("gridos.locale") : null));
  const [cur, setCur] = useState<Currency>("USD");
  useEffect(() => { applyLocale(loc); try { localStorage.setItem("gridos.locale", loc); } catch { /* private mode */ } }, [loc]);
  setActiveLocale(loc);                                   // synchronous: panels read the active locale while rendering, an effect would be one render late
  const license = useLicense();
  const acts = script.state === "ready" ? filterActs(script.data.acts, license) : [];
  const panel = acts[active]?.panel;
  return (
    <LicenseProvider value={license}>
      <header>
        <h1>⚡ GRID-OS</h1>
        <span className="pill">{health.state === "ready" ? `${health.data.pqc_active ? "🔐 PQC active · " : "⚠ classical · "}${health.data.kem}` : "…"}</span>
        <span className="pill">{health.state === "ready" ? `v${health.data.version}` : ""}</span>
        {(profile || license.info) && <span className="pill" data-testid="edition">{profile?.edition ?? license.info?.edition}{license.info?.mode === "sandbox" ? " · sandbox" : ""}</span>}
        {workbench && <span className="pill">{t(loc, "layers")}</span>}
        <label className="pill">{t(loc, "language")}{" "}<select aria-label="language" value={loc} onChange={(e) => setLoc(parseLocale(e.target.value))}>{LOCALES.map((l) => <option key={l} value={l}>{l}</option>)}</select></label>
        <label className="pill">{t(loc, "currency")}{" "}<select aria-label="currency" value={cur} onChange={(e) => setCur(e.target.value as Currency)}>{CURRENCIES.map((c) => <option key={c} value={c}>{c}</option>)}</select>{" "}<span data-testid="money-sample">{formatMoney(1234567.5, cur, loc)}</span></label>
      </header>
      <div className="operation-banner" aria-live="polite">
        <strong>{info?.operation_banner ?? (info ? "SHADOW MODE: READ-ONLY (0% CONTROL RISK)" : "Operation mode unavailable")}</strong>
        {info?.operation_mode === "SHADOW_READONLY" && <span>Grid-OS control output is blocked. Site hardware interlock is unverified.</span>}
      </div>
      {workbench && script.state === "ready" && <DemoBar script={{ ...script.data, acts }} active={active} setActive={setActive} loc={loc} />}
      {profile && <EditionWorkspace edition={profile.edition} modules={profile.modules} showTitle={!workbench} />}
      {workbench && <main>
        <OpsPanel active={panel} /><CosimPanel active={panel} /><Gate module="cascade_guard"><CascadePanel active={panel} /></Gate><Gate module="cascade_guard"><GuardPanel active={panel} /></Gate>
        <Gate module="hvdc_multiarea"><VoltagePanel active={panel} /></Gate><Gate module="hvdc_multiarea"><HvdcPanel active={panel} /></Gate><ProtectionPanel active={panel} /><ReplayPanel active={panel} />
        <InertiaPanel /><NetworkDownPanel /><Gate module="black_start"><BlackStartPanel /></Gate><Gate module="curtailment_market"><CrossBorderPanel /></Gate><CyberPanel /><PowerFlowPanel /><ScalePanel /><CoupledPanel /><CommsPanel />
        <V2Panel />
        <SubstationSLD />
        <SandboxPanel />
      </main>}
    </LicenseProvider>
  );
}
