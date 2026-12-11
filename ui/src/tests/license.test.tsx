import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Gate, LicenseProvider, filterActs, isLocked, type LicenseInfo, type LicenseView } from "../license";

const info = (over: Partial<LicenseInfo>): LicenseView => ({ known: true, info: { mode: "enforced", edition: "DISCOM_UTILITY", customer: "x", expires: 1, error: "", core: true,
  modules: ["dlms_meter", "atc_theft"], locked: ["dlr", "cascade_guard", "black_start", "hvdc_multiarea", "curtailment_market"], ...over } });

describe("licence gating in the UI", () => {
  it("hides panels of locked modules and keeps licensed ones", () => {
    render(<LicenseProvider value={info({})}><Gate module="cascade_guard"><div>cascade</div></Gate><Gate module="atc_theft"><div>theft</div></Gate></LicenseProvider>);
    expect(screen.queryByText("cascade")).toBeNull();
    expect(screen.getByText("theft")).toBeTruthy();
  });
  it("fails open (backend still enforces) when the licence is unknown", () => {
    render(<LicenseProvider value={{ known: false, info: null }}><Gate module="cascade_guard"><div>cascade</div></Gate></LicenseProvider>);
    expect(screen.getByText("cascade")).toBeTruthy();
  });
  it("UNLICENSED hides every gated module, core stays", () => {
    const v = info({ edition: "UNLICENSED", modules: [], locked: [] });
    expect(isLocked(v, "dlr")).toBe(true);
    expect(isLocked(v, undefined)).toBe(false);
  });
  it("removes demo acts / nav tabs whose panel is locked", () => {
    const acts = [{ panel: "ops" }, { panel: "cascade" }, { panel: "guard" }, { panel: "hvdc" }, { panel: "replay" }];
    expect(filterActs(acts, info({})).map((a) => a.panel)).toEqual(["ops", "replay"]);
    expect(filterActs(acts, info({ locked: [], modules: ["cascade_guard", "hvdc_multiarea"] })).length).toBe(5);
  });
});
