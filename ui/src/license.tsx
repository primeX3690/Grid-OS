import { createContext, useContext, type ReactNode } from "react";
import { useFetch } from "./hooks";

/** Mirrors GET /api/license. The backend is the ENFORCER (403 LicenseScopeError); the UI only hides what is locked so operators
 *  don't see dead panels. If the endpoint cannot be read the UI fails OPEN (shows everything) - a locked panel would then just show
 *  the 403 in its card; it can never expose data the server refuses. */
export interface LicenseInfo { mode: string; edition: string; customer: string; expires: number; error: string; modules: string[]; locked: string[]; core: boolean }
export type LicenseView = { known: boolean; info: LicenseInfo | null };

const Ctx = createContext<LicenseView>({ known: false, info: null });

/** panel id (as used by the demo script) -> licence module. Panels not listed are CORE and always shown. */
export const PANEL_MODULE: Record<string, string> = {
  cascade: "cascade_guard", guard: "cascade_guard", hvdc: "hvdc_multiarea", voltage: "hvdc_multiarea", blackstart: "black_start", "black-start": "black_start", crossborder: "curtailment_market",
};

export function isLocked(v: LicenseView, module: string | undefined): boolean {
  if (!module || !v.known || !v.info) return false;
  return v.info.locked.includes(module) || (!v.info.modules.includes(module) && v.info.edition === "UNLICENSED");
}

export function useLicense(): LicenseView {
  const r = useFetch<LicenseInfo>("/api/license");
  return r.state === "ready" && Array.isArray(r.data?.locked) && Array.isArray(r.data?.modules) ? { known: true, info: r.data } : { known: false, info: null };
}

export function LicenseProvider({ value, children }: { value: LicenseView; children: ReactNode }) {
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export const useLicenseView = (): LicenseView => useContext(Ctx);

/** Renders children only when `module` is licensed. */
export function Gate({ module, children }: { module: string; children: ReactNode }) {
  return isLocked(useContext(Ctx), module) ? null : <>{children}</>;
}

/** Demo acts / nav tabs whose panel belongs to a locked module are removed. */
export function filterActs<T extends { panel: string }>(acts: T[], v: LicenseView): T[] {
  return acts.filter((a) => !isLocked(v, PANEL_MODULE[a.panel]));
}
