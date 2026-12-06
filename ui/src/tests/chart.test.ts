import { describe, expect, it } from "vitest";
import { drawBars, drawLine, orZero, scaleOf, tickLabel, type Theme } from "../chart";

const theme: Theme = { line: "#111", mut: "#222", acc: "#333", warn: "#444", ok: "#555", fg: "#666" };

function recorder() {
  const calls: [string, ...unknown[]][] = [];
  const g = new Proxy({} as Record<string, unknown>, {
    get: (_t, k: string) => (...a: unknown[]) => { calls.push([k, ...a]); },
    set: (_t, k: string, v) => { calls.push([`set:${k}`, v]); return true; },
  });
  return { g: g as unknown as CanvasRenderingContext2D, calls };
}

describe("chart helpers", () => {
  it("treats null/NaN/inf as 0 like the reference dashboard", () => {
    expect([null, NaN, Infinity, 3].map(orZero)).toEqual([0, 0, 0, 3]);
  });
  it("auto-scales over all series unless limits are given", () => {
    expect(scaleOf([{ y: [1, 5], color: "x" }, { y: [-2, null], color: "y" }], {})).toEqual({ ymin: -2, ymax: 5 });
    expect(scaleOf([{ y: [1, 5], color: "x" }], { ymin: 0, ymax: 10 })).toEqual({ ymin: 0, ymax: 10 });
    expect(scaleOf([], {})).toEqual({ ymin: 0, ymax: 1 });
  });
  it("uses one decimal only for small spans", () => {
    expect(tickLabel(49.5, 2)).toBe("49.5");
    expect(tickLabel(120, 300)).toBe("120");
  });
  it("draws one polyline per series plus the dashed limit line, and nothing for < 2 points", () => {
    const r = recorder();
    drawLine(r.g, 400, 200, [0, 1, 2], [{ y: [1, 2, 3], color: "#abc" }, { y: [3, 2, null], color: "#def" }], { hline: 2 }, theme);
    expect(r.calls.filter((c) => c[0] === "setLineDash").length).toBe(2);               // dash on, dash off
    expect(r.calls.filter((c) => c[0] === "stroke").length).toBe(5 + 1 + 2);            // 5 grid lines + hline + 2 series
    expect(r.calls.filter((c) => c[0] === "lineTo").length).toBeGreaterThan(8);
    const e = recorder();
    drawLine(e.g, 400, 200, [0], [{ y: [1], color: "#abc" }], {}, theme);
    expect(e.calls.every((c) => c[0] === "clearRect")).toBe(true);
  });
  it("colours out-of-band voltages in the warning colour", () => {
    const r = recorder();
    drawBars(r.g, 300, 150, [1.0, 0.9, 1.08], 0.85, 1.1, theme);
    const fills = r.calls.filter((c) => c[0] === "set:fillStyle").map((c) => c[1]);
    expect(fills.slice(1)).toEqual([theme.acc, theme.warn, theme.warn]);                // first fillStyle is the axis-label colour
    expect(r.calls.filter((c) => c[0] === "fillRect").length).toBe(3);
  });
});
