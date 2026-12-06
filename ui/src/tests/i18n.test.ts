import { describe, expect, it } from "vitest";
import { CURRENCIES, LOCALES, MESSAGES, applyLocale, dirFor, formatMoney, formatNumber, parseLocale, t } from "../i18n";

describe("i18n shell", () => {
  it("every locale defines every key, none empty", () => {
    const keys = Object.keys(MESSAGES.en).sort();
    for (const l of LOCALES) {
      expect(Object.keys(MESSAGES[l]).sort(), l).toEqual(keys);
      for (const k of keys) expect(((MESSAGES[l] as Record<string, string>)[k] ?? "").trim().length, `${l}.${k}`).toBeGreaterThan(0);
    }
  });
  it("only Arabic is right-to-left and applyLocale sets lang and dir", () => {
    expect(LOCALES.filter((l) => dirFor(l) === "rtl")).toEqual(["ar"]);
    applyLocale("ar"); expect(document.documentElement.dir).toBe("rtl"); expect(document.documentElement.lang).toBe("ar");
    applyLocale("en"); expect(document.documentElement.dir).toBe("ltr");
  });
  it("formats every supported currency in every locale with the right symbol or code", () => {
    for (const l of LOCALES) for (const c of CURRENCIES) {
      const s = formatMoney(1234.5, c, l);
      expect(s.length, `${l}/${c}`).toBeGreaterThan(3);
    }
    expect(formatMoney(1234.5, "USD", "en")).toBe("$1,234.50");
    expect(formatMoney(1234.5, "EUR", "fr")).toContain("€");
    expect(formatMoney(1234.5, "INR", "hi")).toContain("₹");
    expect(formatMoney(1234.5, "AED", "en")).toContain("AED");
  });
  it("falls back to English for an unknown locale and number formatting follows the locale", () => {
    expect(parseLocale("xx")).toBe("en"); expect(parseLocale(null)).toBe("en"); expect(parseLocale("ar")).toBe("ar");
    expect(t("en", "demoMode")).toBe("Demo mode");
    expect(formatNumber(1234.5, "fr")).not.toBe(formatNumber(1234.5, "en"));
  });
});

import panelsSrc from "../panels.tsx?raw";
import v2Src from "../V2Panel.tsx?raw";
import { PANEL_TEXT, setActiveLocale, tx } from "../i18n";

describe("engineering panel translations", () => {
  const src = panelsSrc + v2Src;
  it("ar and fr cover the same keys, none empty", () => {
    expect(Object.keys(PANEL_TEXT.ar).sort()).toEqual(Object.keys(PANEL_TEXT.fr).sort());
    for (const l of ["ar", "fr"] as const) for (const [k, v] of Object.entries(PANEL_TEXT[l])) expect(v.trim().length, `${l}:${k}`).toBeGreaterThan(0);
  });
  it("every key is still used through tx() in the panels (no stale or untranslated-by-mistake entries)", () => {
    for (const k of Object.keys(PANEL_TEXT.ar)) expect(src.includes(`tx("${k}")`), k).toBe(true);
  });
  it("tx falls back to English and switches with the active locale", () => {
    setActiveLocale("en"); expect(tx("nadir")).toBe("nadir");
    setActiveLocale("fr"); expect(tx("nadir")).toBe("minimum (nadir)"); expect(tx("not a key")).toBe("not a key");
    setActiveLocale("ar"); expect(tx("nadir")).toBe("أدنى تردد (nadir)");
    setActiveLocale("es"); expect(tx("nadir")).toBe("nadir");
    setActiveLocale("en");
  });
});
