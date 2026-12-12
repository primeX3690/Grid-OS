// Contract test: the whole dashboard renders against REAL API responses captured from the Python server (tools/ui_fixtures.py).
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

const files = import.meta.glob("../__fixtures__/*.json", { eager: true, import: "default" }) as Record<string, unknown>;
const fx = (n: string): unknown => files[`../__fixtures__/${n}.json`];
const ROUTES: [RegExp, string][] = [
  [/^\/health/, "health"], [/synthetic-inertia/, "synthetic-inertia"], [/network-down/, "network-down"], [/black-start/, "black-start"], [/cross-border/, "cross-border"],
  [/cyber-attack/, "cyber-attack"], [/sandbox\/compare/, "sandbox-compare"], [/traces\/coupled/, "coupled"], [/^\/comms/, "comms"], [/powerflow\//, "powerflow-ieee14"],
  [/scale\/benchmark/, "scale-benchmark"], [/demo\/script/, "demo-script"], [/traces\/ops/, "ops"], [/traces\/cosim/, "cosim"], [/traces\/cascade/, "cascade"], [/traces\/guard/, "guard"],
  [/voltage-hvdc/, "voltage-hvdc"], [/traces\/hvdc/, "hvdc"], [/traces\/protection/, "protection"], [/traces\/adequacy/, "adequacy"], [/traces\/replay/, "replay"],
];
let failing: RegExp | null = null;

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (failing?.test(url)) return new Response("{}", { status: 503 });
    const hit = ROUTES.find(([re]) => re.test(url));
    if (!hit) return new Response("{}", { status: 404 });
    return new Response(JSON.stringify(fx(hit[1])), { status: 200 });
  }));
});
afterEach(() => { vi.unstubAllGlobals(); failing = null; });

describe("dashboard against real API fixtures", () => {
  it("has a fixture for every route", () => {
    for (const [, n] of ROUTES) expect(fx(n), n).toBeDefined();
  });

  it("renders every panel without an error line", async () => {
    render(<App />);
    await screen.findByText(/① Operations overview/);
    await waitFor(() => expect(screen.queryAllByText("loading…")).toHaveLength(0), { timeout: 5000 });
    expect(screen.queryAllByRole("alert")).toHaveLength(0);
    for (const h of ["① Operations overview", "③ Cascade start", "④ GRID-OS stops the cascade at step 3", "⑥ HVDC support", "Autonomous black start", "Regulatory sandbox", "Scale proof"])
      expect(screen.getByText(new RegExp(h))).toBeTruthy();
    expect(screen.getAllByRole("img").length).toBeGreaterThanOrEqual(12);                // one canvas/svg per chart
  });

  it("shows the cascade story: Line B trips without automation, nothing trips with GRID-OS", async () => {
    render(<App />);
    const casc = (await screen.findByText(/③ Cascade start/)).closest(".card") as HTMLElement;
    await within(casc).findByText("1 trip");
    expect(within(casc).getAllByText(/Step \d/).length).toBeGreaterThanOrEqual(3);
    const guard = (await screen.findByText(/④ GRID-OS stops/)).closest(".card") as HTMLElement;
    await within(guard).findByText("0 trips");
  });

  it("highlights the panel of the selected act and updates the narration", async () => {
    render(<App />);
    const bar = await waitFor(() => { const e = document.getElementById("demobar"); if (!e) throw new Error("no demo bar"); return e; });
    const acts = (fx("demo-script") as { acts: { id: string; panel: string; title: string }[] }).acts;
    const last = acts[acts.length - 1] as { id: string; panel: string; title: string };
    await userEvent.click(within(bar).getByRole("button", { name: last.id }));
    await waitFor(() => expect(document.getElementById(last.panel)?.className).toContain("active"));
    expect(document.getElementById("narr")?.textContent).toContain(last.title);
    expect(document.querySelectorAll(".card.active")).toHaveLength(1);
  });

  it("a failing endpoint degrades one card, not the page", async () => {
    failing = /traces\/hvdc/;
    render(<App />);
    await screen.findByText(/① Operations overview/);
    await waitFor(() => expect(screen.queryAllByText("loading…")).toHaveLength(0), { timeout: 5000 });
    const alerts = screen.getAllByRole("alert");
    expect(alerts).toHaveLength(1);
    expect(alerts[0]?.textContent).toContain("503");
    expect(screen.getByText(/① Operations overview/)).toBeTruthy();
  });

  it("v2 panel requires sign-in and reports a failed login", async () => {
    render(<App />);
    await screen.findByText(/live stream & scenario builder/);
    expect(screen.getByText("not signed in")).toBeTruthy();
    await userEvent.type(screen.getByPlaceholderText("user"), "ops");
    await userEvent.type(screen.getByPlaceholderText("password"), "wrong");
    await userEvent.click(screen.getByRole("button", { name: "sign in" }));
    expect((await screen.findByRole("status")).textContent).toBe("sign-in failed");
  });
  it("switching the language to Arabic flips the page to RTL and reformats money", async () => {
    render(<App />);
    await userEvent.selectOptions(await screen.findByLabelText("language"), "ar");
    expect(document.documentElement.dir).toBe("rtl");
    await userEvent.selectOptions(screen.getByLabelText("currency"), "EUR");
    expect(screen.getByTestId("money-sample").textContent).toContain("€");
    await userEvent.selectOptions(screen.getByLabelText("language"), "en");
    expect(document.documentElement.dir).toBe("ltr");
  });
  it("panel titles follow the language", async () => {
    render(<App />);
    await userEvent.selectOptions(await screen.findByLabelText("language"), "fr");
    expect(await screen.findByText("Redémarrage autonome (black start)")).toBeTruthy();
    await userEvent.selectOptions(screen.getByLabelText("language"), "en");
    expect(await screen.findByText("Autonomous black start")).toBeTruthy();
  });

  it("shows the shadow banner and only factory workflows on a scoped deployment", async () => {
    const fetch = vi.fn(async (url: string) => {
      if (!url.startsWith("/health")) return new Response("{}", { status: 404 });
      return new Response(JSON.stringify({
        ...(fx("health") as object),
        operation_mode: "SHADOW_READONLY",
        operation_banner: "SHADOW MODE: READ-ONLY (0% CONTROL RISK)",
        edition_profile: {edition: "FACTORY_CAMPUS", full_workbench: false, modules: ["md_guard", "savings_report"], locked: []},
      }));
    });
    vi.stubGlobal("fetch", fetch);
    render(<App />);
    await screen.findByRole("heading", { name: "Factory & campus" });
    expect(screen.getByText("SHADOW MODE: READ-ONLY (0% CONTROL RISK)")).toBeTruthy();
    expect(screen.getByRole("button", { name: "15-minute demand guard" })).toBeTruthy();
    expect(screen.queryByText(/Cascading failure guard/)).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Solar/BESS savings report" }));
    expect(screen.getByLabelText("Historical meter CSV")).toBeTruthy();
    expect(fetch.mock.calls.map(([url]) => url)).not.toContain("/demo/script");
  });
});
