// Runs the dashboard's real JavaScript in jsdom against a live GRID-OS server and checks that every panel populates.
// Usage: node tools/dashboard_smoke.mjs http://127.0.0.1:8099        (needs: cd tools && npm i jsdom)
import { JSDOM, VirtualConsole } from "jsdom";
const base = process.argv[2] || "http://127.0.0.1:8099";
const errors = [];
const vc = new VirtualConsole();
vc.on("jsdomError", e => errors.push("jsdomError: " + (e.detail?.message || e.message)));
vc.on("error", m => errors.push("console.error: " + m));
const html = await (await fetch(base + "/")).text();
let draws = 0;
const ctx = new Proxy({}, { get: (_, k) => (k === "measureText" ? () => ({ width: 10 }) : (...a) => { if (k === "lineTo" || k === "fillRect") draws++; }), set: () => true });
const dom = new JSDOM(html, { runScripts: "dangerously", url: base + "/", pretendToBeVisual: true, virtualConsole: vc,
  beforeParse(w) {
    w.fetch = (u, o) => fetch(new URL(u, base), o);
    w.HTMLCanvasElement.prototype.getContext = () => ctx;
    Object.defineProperty(w.HTMLElement.prototype, "clientWidth", { get: () => 420 });
    Object.defineProperty(w.HTMLElement.prototype, "clientHeight", { get: () => 190 });
    w.Element.prototype.scrollIntoView = () => {};
    w.HTMLMediaElement.prototype.play = () => Promise.resolve();
    w.addEventListener("error", e => errors.push("window.error: " + e.message));
    w.addEventListener("unhandledrejection", e => errors.push("unhandledrejection: " + e.reason));
  } });
const d = dom.window.document;
const need = ["k_ops", "k_cosim", "k_cascade", "k_guard", "k_vh", "k_hvdc", "k_prot", "k_replay", "k_adeq", "k_si", "k_nd", "k_bs", "k_xb", "k_cy", "k_pf", "k_sc", "k_cp", "k_cm"];
const t0 = Date.now();
while (Date.now() - t0 < 240000 && !(need.every(id => d.getElementById(id).textContent.trim().length > 0) && d.getElementById("sandbox").textContent.length > 40 && d.getElementById("t_replay").textContent.length > 40)) await new Promise(r => setTimeout(r, 500));
const empty = need.filter(id => d.getElementById(id).textContent.trim().length === 0);
const btns = d.querySelectorAll("#actbtns button").length;
const results = { empty_panels: empty, act_buttons: btns, canvas_draw_calls: draws, errors, secs: (Date.now() - t0) / 1000 };
for (let i = 0; i < btns; i++) {                       // Demo mode: every act must light exactly its own panel
  d.querySelectorAll("#actbtns button")[i].click();
  const act = d.querySelectorAll(".card.active");
  results["act" + (i + 1)] = act.length === 1 ? act[0].id : "BAD(" + act.length + ")";
}
results.narration = d.getElementById("narr").textContent.slice(0, 60);
results.tables_in_replay = d.querySelectorAll("#t_replay table").length;
results.cascade_steps = d.querySelectorAll("#s_cascade li").length;
results.guard_steps = d.querySelectorAll("#s_guard li").length;
console.log(JSON.stringify(results, null, 1));
process.exit(empty.length || errors.length || btns !== 8 ? 1 : 0);
