// Pure state machine for the /ws/v2/stream protocol (messages: auth_ok, frame, done|stopped, injected, error).
export type Point = [t: number, f: number];
export interface StreamState { series: Record<string, Point[]>; t: number; latest: Record<string, number>; log: string[] }
export type ServerMsg =
  | { type: "auth_ok" }
  | { type: "frame"; t: number; f_hz: Record<string, number> }
  | { type: "done" | "stopped"; nadir_hz?: unknown; shed_mw?: unknown }
  | { type: "injected"; t: number; detail: string }
  | { type: "error"; code: string; detail?: string };

export const emptyStream = (): StreamState => ({ series: {}, t: 0, latest: {}, log: [] });
const MAX_POINTS = 5000;                  // a long-running stream must not grow the browser without bound

export function reduce(s: StreamState, m: ServerMsg): StreamState {
  switch (m.type) {
    case "frame": {
      const series = { ...s.series };
      for (const [n, f] of Object.entries(m.f_hz)) {
        const prev = series[n] ?? [];
        series[n] = (prev.length >= MAX_POINTS ? prev.slice(prev.length - MAX_POINTS + 1) : prev).concat([[m.t, f]]);
      }
      return { ...s, series, t: m.t, latest: m.f_hz };
    }
    case "done":
    case "stopped":
      return { ...s, log: [`done: nadir ${JSON.stringify(m.nadir_hz)} shed ${JSON.stringify(m.shed_mw)}`, ...s.log] };
    case "injected":
      return { ...s, log: [`t=${m.t} s: ${m.detail}`, ...s.log] };
    case "error":
      return { ...s, log: [`error: ${m.code} ${m.detail ?? ""}`, ...s.log] };
    default:
      return s;
  }
}

/** y-range used by the live chart: always includes the 49.5–50.1 Hz band, like the reference dashboard. */
export function streamRange(s: StreamState): { lo: number; hi: number; tmax: number } {
  let lo = 49.5, hi = 50.1, tmax = 0;
  for (const pts of Object.values(s.series)) for (const [t, f] of pts) { lo = Math.min(lo, f); hi = Math.max(hi, f); tmax = Math.max(tmax, t); }
  return { lo, hi, tmax };
}
