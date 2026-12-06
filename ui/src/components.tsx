import { useEffect, useRef, type ReactNode } from "react";
import { drawBars, drawLine, readTheme, type LineOpts, type Series } from "./chart";
import type { Loadable } from "./hooks";

export type Tone = "ok" | "bad" | undefined;
export type KpiItem = [value: string | number, label: string, tone?: Tone];

export function Kpis({ items }: { items: KpiItem[] }) {
  return (
    <div className="kpis">
      {items.map(([v, l, c], i) => (
        <div className="kpi" key={i}>
          <b className={c ?? ""}>{v}</b>
          <span>{l}</span>
        </div>
      ))}
    </div>
  );
}

export function Legend({ children }: { children: ReactNode }) {
  return <div className="legend">{children}</div>;
}
export const Swatch = ({ color }: { color: string }) => <i style={{ background: `var(${color})` }} />;

export function Card({ id, title, wide, active, children }: { id?: string; title: ReactNode; wide?: boolean; active?: boolean; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => { if (active) ref.current?.scrollIntoView?.({ behavior: "smooth", block: "center" }); }, [active]);
  return (
    <div ref={ref} id={id} className={`card${wide ? " wide" : ""}${active ? " active" : ""}`}>
      <h2>{title}</h2>
      {children}
    </div>
  );
}

/** Renders a loaded trace or a loading/error line; keeps one failing endpoint from taking the page down. */
export function Loaded<T>({ s, children }: { s: Loadable<T>; children: (d: T) => ReactNode }) {
  if (s.state === "loading") return <div className="legend">loading…</div>;
  if (s.state === "error") return <div className="legend bad" role="alert">unavailable: {s.message}</div>;
  return <>{children(s.data)}</>;
}

function useCanvas(draw: (g: CanvasRenderingContext2D, w: number, h: number) => void, deps: unknown[]) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const render = () => {
      const g = c.getContext("2d");
      if (!g) return;                                   // jsdom has no canvas: nothing to draw, data tests still run
      const d = window.devicePixelRatio || 1, w = c.clientWidth || 600, h = c.clientHeight || 190;
      c.width = w * d; c.height = h * d;
      g.setTransform(d, 0, 0, d, 0, 0);
      draw(g, w, h);
    };
    render();
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(render) : null;
    ro?.observe(c);
    return () => ro?.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return ref;
}

export function LineChart({ x, series, opts, label }: { x: number[]; series: { y: (number | null)[]; color: string }[]; opts?: LineOpts; label: string }) {
  const ref = useCanvas((g, w, h) => {
    const th = readTheme();
    const resolved: Series[] = series.map((s) => ({ y: s.y, color: s.color.startsWith("--") ? (th as unknown as Record<string, string>)[s.color.slice(2)] ?? s.color : s.color }));
    drawLine(g, w, h, x, resolved, opts ?? {}, th);
  }, [x, series, opts]);
  return <canvas ref={ref} role="img" aria-label={label} />;
}

export function BarChart({ y, ymin, ymax, label }: { y: number[]; ymin: number; ymax: number; label: string }) {
  const ref = useCanvas((g, w, h) => drawBars(g, w, h, y, ymin, ymax, readTheme()), [y, ymin, ymax]);
  return <canvas ref={ref} role="img" aria-label={label} />;
}
