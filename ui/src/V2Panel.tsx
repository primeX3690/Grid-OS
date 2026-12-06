import { tx } from "./i18n";
import { useEffect, useReducer, useRef, useState } from "react";
import { V2Client, wsUrl } from "./api";
import { Card, Kpis, Legend, LineChart } from "./components";
import { emptyStream, reduce, streamRange, type ServerMsg, type StreamState } from "./v2stream";

const COLORS = ["#38bdf8", "#fbbf24", "#34d399", "#f87171", "#a78bfa", "#fb923c"];
const INJECT = [
  ["trip gas-1 (North)", { type: "unit_trip", area: "North", unit: "gas-1" }],
  ["+60 MW load (South)", { type: "load_step", area: "South", mw: 60 }],
  ["renewables ×0.5 (South)", { type: "renewable_drop", area: "South", factor: 0.5 }],
] as const;

type Act = ServerMsg | { type: "reset" } | { type: "log"; text: string };
const reducer = (s: StreamState, a: Act): StreamState => (a.type === "reset" ? emptyStream() : a.type === "log" ? { ...s, log: [a.text, ...s.log] } : reduce(s, a));

export function V2Panel() {
  const client = useRef(new V2Client());
  const ws = useRef<WebSocket | null>(null);
  const [who, setWho] = useState<string | null>(null);
  const [msg, setMsg] = useState("");
  const [user, setUser] = useState("");
  const [pass, setPass] = useState("");
  const [spec, setSpec] = useState("");
  const [st, dispatch] = useReducer(reducer, undefined, emptyStream);
  const viewer = client.current.role === "viewer";

  useEffect(() => () => ws.current?.close(), []);

  const signIn = async () => {
    const r = await client.current.login(user, pass);
    if (r !== "ok") { setMsg(r === "locked" ? "locked out for a minute" : "sign-in failed"); return; }
    setPass(""); setMsg(""); setWho(`${user} · ${client.current.role}`);
    const t = await client.current.call<unknown>("/api/v2/scenario/template");
    setSpec(JSON.stringify(t.body, null, 1));
  };
  const signOut = () => { ws.current?.close(); client.current.logout(); setWho(null); dispatch({ type: "reset" }); };
  const parse = (): unknown | null => { try { return JSON.parse(spec); } catch (e) { dispatch({ type: "log", text: `JSON error: ${(e as Error).message}` }); return null; } };

  const validate = async () => {
    const s = parse(); if (s == null) return;
    const r = await client.current.call<{ areas: number; events: number; duration_s: number; detail?: unknown }>("/api/v2/scenario/validate", { method: "POST", body: JSON.stringify(s) });
    dispatch({ type: "log", text: r.ok && r.body ? `valid: ${r.body.areas} areas, ${r.body.events} events, ${r.body.duration_s} s` : `invalid: ${JSON.stringify(r.body?.detail).slice(0, 400)}` });
  };

  const go = () => {
    ws.current?.close(); dispatch({ type: "reset" });
    let scenario: unknown = undefined;
    if (!viewer) { scenario = parse(); if (scenario == null) return; }
    const sock = new WebSocket(wsUrl());
    ws.current = sock;
    sock.onopen = () => sock.send(JSON.stringify({ type: "auth", token: client.current.token }));
    sock.onmessage = (ev: MessageEvent<string>) => {
      const m = JSON.parse(ev.data) as ServerMsg;
      if (m.type === "auth_ok") sock.send(JSON.stringify({ type: "start", speed: 10, ...(scenario ? { scenario } : {}) }));
      else dispatch(m);
    };
  };
  const stop = () => { if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify({ type: "stop" })); };
  const inject = (i: number) => { const e = INJECT[i]; if (e && ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify({ type: "inject", event: e[1] })); };

  const names = Object.keys(st.series);
  const { lo, hi, tmax } = streamRange(st);
  const x = names.length ? (st.series[names[0] as string] ?? []).map((p) => p[0]) : [];
  return (
    <Card id="p_v2" wide title={<>v2 — live stream &amp; scenario builder <span className="pill">{who ?? "not signed in"}</span></>}>
      {!who ? (
        <div>
          <input placeholder="user" autoComplete="username" value={user} onChange={(e) => setUser(e.target.value)} />{" "}
          <input placeholder="password" type="password" autoComplete="current-password" value={pass} onChange={(e) => setPass(e.target.value)} />{" "}
          <button onClick={signIn}>{tx("sign in")}</button> <span className="legend" role="status">{msg}</span>
        </div>
      ) : (
        <div>
          <Kpis items={[[`${st.t.toFixed(1)} s`, "sim time"], ...Object.entries(st.latest).map(([n, f]): [string, string] => [f.toFixed(3), `${n} Hz`])]} />
          <textarea aria-label="scenario" spellCheck={false} readOnly={viewer} value={spec} onChange={(e) => setSpec(e.target.value)} className="spec" />
          <div>
            {!viewer && <button onClick={validate}>{tx("validate")}</button>} <button onClick={go}>▶ stream live</button> <button onClick={stop}>■ stop</button>{" "}
            {!viewer && <select aria-label="inject event" value="" onChange={(e) => e.target.value !== "" && inject(Number(e.target.value))}><option value="">{tx("inject event…")}</option>{INJECT.map((e, i) => <option key={i} value={i}>{e[0]}</option>)}</select>}{" "}
            <button onClick={signOut}>{tx("sign out")}</button>
          </div>
          <LineChart label={tx("live frequency")} x={x.length > 1 ? x : [0, 1]} series={names.map((n, i) => ({ y: (st.series[n] ?? []).map((p) => p[1]), color: COLORS[i % 6] as string }))} opts={{ ymin: lo, ymax: hi }} />
          <Legend>{names.map((n, i) => <span key={n}><i style={{ background: COLORS[i % 6] }} />{n}</span>)} · frequency (Hz), {lo.toFixed(2)}–{hi.toFixed(2)} over {tmax.toFixed(0)} s</Legend>
          <Legend><pre className="log">{st.log.join("\n")}</pre></Legend>
        </div>
      )}
    </Card>
  );
}
