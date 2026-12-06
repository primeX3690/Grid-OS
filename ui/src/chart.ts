// Pure canvas drawing helpers (no DOM lookups): everything the chart needs is passed in, so it can be unit-tested with a recording context.
export interface Theme { line: string; mut: string; acc: string; warn: string; ok: string; fg: string }
export interface Series { y: (number | null)[]; color: string }
export interface LineOpts { ymin?: number; ymax?: number; hline?: number }

const PAD = 28;

/** Finite values only: `null`/NaN (simulation gaps) are drawn as 0 by the reference dashboard; we keep that behaviour via `orZero`. */
export const orZero = (v: number | null | undefined): number => (v == null || !Number.isFinite(v) ? 0 : v);

export function scaleOf(series: Series[], o: LineOpts): { ymin: number; ymax: number } {
  const all = series.flatMap((s) => s.y.map(orZero));
  const lo = all.length ? all.reduce((a, b) => Math.min(a, b), Infinity) : 0;
  const hi = all.length ? all.reduce((a, b) => Math.max(a, b), -Infinity) : 1;
  return { ymin: o.ymin ?? lo, ymax: o.ymax ?? hi };
}

export const tickLabel = (v: number, span: number): string => v.toFixed(Math.abs(span) < 5 ? 1 : 0);

export function drawLine(g: CanvasRenderingContext2D, w: number, h: number, x: number[], series: Series[], o: LineOpts, theme: Theme): void {
  g.clearRect(0, 0, w, h);
  if (x.length < 2) return;
  const { ymin, ymax } = scaleOf(series, o);
  const x0 = x[0] as number, x1 = x[x.length - 1] as number;
  const X = (v: number) => PAD + ((v - x0) / (x1 - x0 || 1)) * (w - PAD - 6);
  const Y = (v: number) => h - 18 - ((v - ymin) / (ymax - ymin || 1)) * (h - 26);
  g.strokeStyle = theme.line; g.fillStyle = theme.mut; g.font = "10px sans-serif"; g.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = ymin + ((ymax - ymin) * i) / 4, yy = Y(v);
    g.beginPath(); g.moveTo(PAD, yy); g.lineTo(w - 6, yy); g.stroke();
    g.fillText(tickLabel(v, ymax - ymin), 0, yy + 3);
  }
  if (o.hline != null) {
    g.setLineDash([4, 3]); g.beginPath(); g.moveTo(PAD, Y(o.hline)); g.lineTo(w - 6, Y(o.hline)); g.stroke(); g.setLineDash([]);
  }
  for (const s of series) {
    g.strokeStyle = s.color; g.lineWidth = 1.8; g.beginPath();
    s.y.forEach((v, i) => { const px = X(x[i] ?? x0), py = Y(orZero(v)); if (i) g.lineTo(px, py); else g.moveTo(px, py); });
    g.stroke();
  }
}

export function drawBars(g: CanvasRenderingContext2D, w: number, h: number, y: number[], ymin: number, ymax: number, theme: Theme): void {
  g.clearRect(0, 0, w, h);
  if (!y.length) return;
  const bw = (w - 34) / y.length;
  g.fillStyle = theme.mut; g.font = "10px sans-serif";
  for (const v of [ymin, (ymin + ymax) / 2, ymax]) g.fillText(v.toFixed(2), 0, h - 18 - ((v - ymin) / (ymax - ymin)) * (h - 26) + 3);
  y.forEach((v, i) => {
    const hh = Math.max(1, ((v - ymin) / (ymax - ymin)) * (h - 26));
    g.fillStyle = v < 0.95 || v > 1.05 ? theme.warn : theme.acc;
    g.fillRect(30 + i * bw, h - 18 - hh, Math.max(1, bw - 1), hh);
  });
}

export const readTheme = (el: Element = document.documentElement): Theme => {
  const cs = getComputedStyle(el), v = (n: string, d: string) => cs.getPropertyValue(n).trim() || d;
  return { line: v("--line", "#24334f"), mut: v("--mut", "#8aa0c0"), acc: v("--acc", "#38bdf8"), warn: v("--warn", "#f97316"), ok: v("--ok", "#22c55e"), fg: v("--fg", "#e8eef9") };
};
