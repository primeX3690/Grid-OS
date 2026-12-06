// End-to-end check of the v2 panel in jsdom against a live server: sign in, validate, stream over WebSocket, inject an event, read the summary.
// Usage: GRIDOS_ADMIN_PASSWORD=... node tools/dashboard_v2_smoke.mjs http://127.0.0.1:8099 admin <password>
import { JSDOM, VirtualConsole } from "jsdom";
const [base, user, pass] = [process.argv[2] || "http://127.0.0.1:8099", process.argv[3] || "admin", process.argv[4]];
const errors = [];
const vc = new VirtualConsole(); vc.on("jsdomError", e => errors.push("jsdomError: " + (e.detail?.message || e.message)));
const html = await (await fetch(base + "/")).text();
const ctx = new Proxy({}, { get: (_, k) => (k === "measureText" ? () => ({ width: 10 }) : () => {}), set: () => true });
const dom = new JSDOM(html, { runScripts: "dangerously", url: base + "/", pretendToBeVisual: true, virtualConsole: vc,
  beforeParse(w) { w.fetch = (u, o) => fetch(new URL(u, base), o); w.HTMLCanvasElement.prototype.getContext = () => ctx;
    Object.defineProperty(w.HTMLElement.prototype, "clientWidth", { get: () => 420 }); w.Element.prototype.scrollIntoView = () => {};
    w.HTMLMediaElement.prototype.play = () => Promise.resolve(); } });
const d = dom.window.document, $ = id => d.getElementById(id), sleep = ms => new Promise(r => setTimeout(r, ms));
const until = async (f, ms = 20000) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (f()) return true; await sleep(100); } return false; };
$("v2u").value = user; $("v2p").value = pass; $("v2in").click();
const out = { signed_in: await until(() => $("v2main").style.display === "block") };
out.who = $("v2who").textContent; out.spec_loaded = await until(() => $("v2spec").value.includes("North"));
$("v2check").click(); out.validated = await until(() => $("v2log").textContent.includes("valid:"));
$("v2go").click(); out.streamed = await until(() => $("k_v2").textContent.includes("North"));
const inj = $("v2inj"); inj.value = inj.options[1].value; inj.dispatchEvent(new dom.window.Event("change"));
out.injected = await until(() => $("v2log").textContent.includes("tripped"));
out.finished = await until(() => $("v2log").textContent.includes("nadir"), 60000);
out.errors = errors;
console.log(JSON.stringify(out));
process.exit(out.signed_in && out.spec_loaded && out.validated && out.streamed && out.injected && out.finished && !errors.length ? 0 : 1);
