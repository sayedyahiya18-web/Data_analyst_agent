"use client";

import { useEffect, useRef, useState } from "react";

// Consistent styling applied on top of any figure coming from the backend or the sandbox.
const BASE_LAYOUT = {
  font: { family: "Inter, ui-sans-serif, system-ui, sans-serif", size: 12, color: "#344054" },
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  colorway: ["#1e3a5f", "#0f8b8d", "#8a9bb0", "#c08457", "#5b7c99", "#7aa59a", "#a1a1aa", "#8b6f9e"],
  hoverlabel: { bgcolor: "#ffffff", bordercolor: "#d0d5dd", font: { color: "#101828" } },
  legend: { orientation: "h", y: -0.18, font: { size: 11 } },
  autosize: true,
};

let plotlyPromise: Promise<any> | null = null;
function loadPlotly() {
  plotlyPromise ??= import("plotly.js-dist-min").then((m: any) => m.default ?? m);
  return plotlyPromise;
}

export function Plot({ figure, height }: { figure: any; height?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const el = ref.current;
    if (!el || !figure) return;
    loadPlotly()
      .then((Plotly) => {
        if (!alive) return;
        const layout = {
          ...(figure.layout ?? {}),
          ...BASE_LAYOUT,
          template: undefined,
          height: height ?? figure.layout?.height ?? 340,
          margin: { l: 56, r: 16, t: figure.layout?.title?.text ? 36 : 12, b: 48, ...(figure.layout?.margin ?? {}) },
          xaxis: { gridcolor: "#eef1f5", zeroline: false, automargin: true, ...(figure.layout?.xaxis ?? {}) },
          yaxis: { gridcolor: "#eef1f5", zeroline: false, automargin: true, ...(figure.layout?.yaxis ?? {}) },
        };
        return Plotly.react(el, figure.data ?? [], layout, {
          responsive: true, displaylogo: false,
          modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
        });
      })
      .catch((e) => alive && setErr(String(e)));
    return () => {
      alive = false;
    };
  }, [figure, height]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el && plotlyPromise) plotlyPromise.then((P) => P.purge(el)).catch(() => undefined);
    };
  }, []);

  if (err) return <div className="py-6 text-center text-xs text-bad">Chart failed to render: {err}</div>;
  if (!figure) return null;
  return <div ref={ref} className="w-full" style={{ minHeight: height ?? figure.layout?.height ?? 340 }} />;
}

export function ChartCard({ title, figure, height }: { title: string; figure: any; height?: number }) {
  return (
    <div className="animate-in rounded-xl border border-line bg-surface p-4">
      <div className="mb-1 text-sm font-medium text-ink">{title}</div>
      <Plot figure={figure} height={height} />
    </div>
  );
}
