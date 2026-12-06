import { describe, expect, it } from "vitest";
import { emptyStream, reduce, streamRange } from "../v2stream";

describe("v2 stream reducer", () => {
  it("accumulates frames per area and keeps the latest values", () => {
    let s = emptyStream();
    s = reduce(s, { type: "frame", t: 0.5, f_hz: { North: 50, South: 49.98 } });
    s = reduce(s, { type: "frame", t: 1.0, f_hz: { North: 49.9, South: 49.97 } });
    expect(s.series.North).toEqual([[0.5, 50], [1.0, 49.9]]);
    expect(s.latest).toEqual({ North: 49.9, South: 49.97 });
    expect(s.t).toBe(1.0);
  });
  it("logs completion, injections and errors newest first", () => {
    let s = emptyStream();
    s = reduce(s, { type: "injected", t: 3, detail: "gas-1 tripped" });
    s = reduce(s, { type: "error", code: "bad_event" });
    s = reduce(s, { type: "done", nadir_hz: { North: 49.1 }, shed_mw: { North: 0 } });
    expect(s.log[0]).toContain("done: nadir");
    expect(s.log[1]).toBe("error: bad_event ");
    expect(s.log[2]).toBe("t=3 s: gas-1 tripped");
  });
  it("bounds memory on long streams", () => {
    let s = emptyStream();
    for (let i = 0; i < 6000; i++) s = reduce(s, { type: "frame", t: i, f_hz: { A: 50 } });
    expect((s.series.A ?? []).length).toBe(5000);
    expect(s.series.A?.[0]?.[0]).toBe(1000);
  });
  it("ignores auth_ok and always includes the 49.5–50.1 band in the range", () => {
    const s = reduce(emptyStream(), { type: "auth_ok" });
    expect(streamRange(s)).toEqual({ lo: 49.5, hi: 50.1, tmax: 0 });
    const t = reduce(s, { type: "frame", t: 9, f_hz: { A: 48.7 } });
    expect(streamRange(t).lo).toBe(48.7);
  });
});
