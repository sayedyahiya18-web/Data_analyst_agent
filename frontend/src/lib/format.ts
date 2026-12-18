export function num(x: unknown, digits = 2): string {
  if (x === null || x === undefined || x === "") return "—";
  const v = typeof x === "number" ? x : Number(x);
  if (!Number.isFinite(v)) return String(x);
  const a = Math.abs(v);
  if (a >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (a >= 1e4) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (a >= 1 || a === 0) return v.toLocaleString(undefined, { maximumFractionDigits: digits });
  return v.toPrecision(Math.max(2, digits));
}

export function pct(x: unknown, digits = 1): string {
  if (x === null || x === undefined) return "—";
  const v = Number(x);
  return Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : "—";
}

export function pval(p: unknown): string {
  if (p === null || p === undefined) return "—";
  const v = Number(p);
  if (!Number.isFinite(v)) return "—";
  return v < 0.001 ? "< 0.001" : v.toFixed(4);
}

export function bytes(b: number | null | undefined): string {
  if (!b && b !== 0) return "—";
  const u = ["B", "KB", "MB", "GB"];
  let i = 0;
  let v = b;
  while (v >= 1024 && i < u.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(i ? 1 : 0)} ${u[i]}`;
}

export function when(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : iso + "Z");
  const diff = (Date.now() - d.getTime()) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} h ago`;
  return d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function cell(v: unknown): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString() : num(v, 4);
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "string" && /^\d{4}-\d{2}-\d{2}T00:00:00/.test(v)) return v.slice(0, 10);
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

export const KIND_LABELS: Record<string, string> = {
  eda: "EDA",
  stats: "Statistical test",
  insights: "Insights",
  chat: "AI analyst",
  cleaning: "Cleaning",
  forecast: "Forecast",
  prediction: "Predictions",
  explain: "Explainability",
  whatif: "What-if",
  anomalies: "Anomalies",
  agent_run: "Autonomous run",
};
