"use client";

import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import { useEffect, useState } from "react";
import { NeedDataset } from "@/components/NeedDataset";
import { Plot } from "@/components/Plot";
import {
  Badge, Button, Card, DataTable, ErrorBox, Field, Input, KeyValue, PageHeader, Select, Spinner, Tabs, cx,
} from "@/components/ui";
import { api, Table } from "@/lib/api";
import { num } from "@/lib/format";
import { useLoad, useSchema } from "@/lib/hooks";

export default function ExplorerPage() {
  return (
    <>
      <PageHeader title="Dataset Explorer" description="Browse rows, inspect the schema and profile individual columns." />
      <NeedDataset>{(id) => <Explorer id={id} />}</NeedDataset>
    </>
  );
}

const TYPE_TONE: Record<string, "navy" | "teal" | "neutral" | "warn"> = {
  numeric: "navy", categorical: "teal", datetime: "warn", binary: "teal", boolean: "teal",
};

function Explorer({ id }: { id: number }) {
  const [tab, setTab] = useState<"data" | "schema" | "chart">("data");
  const schema = useSchema(id);
  const [col, setCol] = useState<string | null>(null);
  useEffect(() => setCol(null), [id]);
  return (
    <>
      <Tabs value={tab} onChange={setTab} tabs={[{ id: "data", label: "Data" }, { id: "schema", label: "Schema & profiling", count: schema.columns.length }, { id: "chart", label: "Chart builder" }]} />
      {tab === "data" && <DataView id={id} />}
      {tab === "schema" && (
        <div className="grid gap-6 xl:grid-cols-5">
          <Card title="Columns" subtitle={schema.data ? `${num(schema.data.n_rows)} rows · ${schema.data.memory_mb} MB in memory` : undefined} className="xl:col-span-3" pad={false}>
            {schema.loading && <div className="px-5"><Spinner /></div>}
            <ErrorBox error={schema.error} />
            <table className="w-full text-sm">
              <thead className="bg-canvas text-xs text-muted"><tr>{["Column", "Type", "Missing", "Unique", "Range / sample"].map((h) => <th key={h} className="px-4 py-2 text-left font-medium">{h}</th>)}</tr></thead>
              <tbody>
                {schema.data?.columns.map((c) => (
                  <tr key={c.name} onClick={() => setCol(c.name)} className={cx("cursor-pointer border-t border-line hover:bg-navy-50/40", col === c.name && "bg-navy-50/60")}>
                    <td className="px-4 py-2 font-medium">{c.name}<div className="text-[11px] font-normal text-faint">{c.dtype}</div></td>
                    <td className="px-4 py-2"><Badge tone={TYPE_TONE[c.semantic_type] ?? "neutral"}>{c.semantic_type}</Badge></td>
                    <td className={cx("px-4 py-2 tabular-nums", c.missing_pct > 20 ? "text-bad" : c.missing_pct > 0 ? "text-warn" : "text-muted")}>{c.missing_pct}%</td>
                    <td className="px-4 py-2 tabular-nums text-muted">{num(c.unique)}</td>
                    <td className="max-w-[260px] truncate px-4 py-2 text-xs text-muted">
                      {c.min !== undefined ? `${num(c.min as number)} – ${num(c.max as number)}` : (c.sample ?? []).map(String).join(", ")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
          <div className="xl:col-span-2">{col ? <ColumnProfile id={id} col={col} /> : <Card><p className="text-sm text-muted">Select a column to see its profile and distribution.</p></Card>}</div>
        </div>
      )}
      {tab === "chart" && <ChartBuilder id={id} columns={schema.columns} numeric={schema.numeric} categorical={schema.categorical} />}
    </>
  );
}

function DataView({ id }: { id: number }) {
  const [offset, setOffset] = useState(0);
  const [sort, setSort] = useState<{ col: string; desc: boolean } | null>(null);
  const [q, setQ] = useState("");
  const [search, setSearch] = useState("");
  const limit = 100;
  useEffect(() => { setOffset(0); setSort(null); setSearch(""); setQ(""); }, [id]);
  const params = new URLSearchParams({ offset: String(offset), limit: String(limit) });
  if (sort) { params.set("sort", sort.col); params.set("desc", String(sort.desc)); }
  if (search) params.set("search", search);
  const { data, error, loading } = useLoad<Table & { offset: number }>(() => api(`/api/datasets/${id}/preview?${params}`), [id, offset, sort?.col, sort?.desc, search]);
  return (
    <Card pad={false}>
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3">
        <form onSubmit={(e) => { e.preventDefault(); setOffset(0); setSearch(q); }} className="flex items-center gap-2">
          <div className="relative">
            <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-faint" />
            <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search all columns" className="w-72 pl-8" />
          </div>
          <Button type="submit" size="sm">Search</Button>
          {search && <Button size="sm" variant="ghost" onClick={() => { setQ(""); setSearch(""); }}>Clear</Button>}
        </form>
        <div className="flex items-center gap-2 text-xs text-muted">
          {data && <span>{num(offset + 1)}–{num(Math.min(offset + limit, data.total_rows))} of {num(data.total_rows)}</span>}
          <Button size="sm" variant="ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))}><ChevronLeft className="h-4 w-4" /></Button>
          <Button size="sm" variant="ghost" disabled={!data || offset + limit >= data.total_rows} onClick={() => setOffset(offset + limit)}><ChevronRight className="h-4 w-4" /></Button>
        </div>
      </div>
      <div className="p-4">
        <ErrorBox error={error} />
        {loading && !data ? <Spinner /> : data && (
          <DataTable columns={data.columns} rows={data.rows} maxHeight={560} sort={sort}
            onSort={(c) => setSort((s) => (s?.col === c ? { col: c, desc: !s.desc } : { col: c, desc: false }))} />
        )}
      </div>
    </Card>
  );
}

function ColumnProfile({ id, col }: { id: number; col: string }) {
  const { data, error, loading } = useLoad<any>(() => api(`/api/datasets/${id}/column/${encodeURIComponent(col)}`), [id, col]);
  return (
    <Card title={col} subtitle={data ? `${data.semantic_type} · ${data.dtype}` : undefined}>
      <ErrorBox error={error} />
      {loading && <Spinner />}
      {data && (
        <>
          <Plot figure={data.figure} height={260} />
          <div className="mt-3">
            {data.semantic_type === "numeric" ? (
              <KeyValue items={[["Mean", num(data.stats.mean)], ["Median", num(data.stats.median)], ["Mode", num(data.stats.mode)],
                ["Std. deviation", num(data.stats.std)], ["Variance", num(data.stats.variance)], ["Min / Max", `${num(data.stats.min)} / ${num(data.stats.max)}`],
                ["Q1 / Q3", `${num(data.stats.q1)} / ${num(data.stats.q3)}`], ["P5 / P95", `${num(data.stats.p05)} / ${num(data.stats.p95)}`],
                ["Skewness", num(data.stats.skewness, 3)], ["Kurtosis", num(data.stats.kurtosis, 3)], ["Missing", num(data.stats.missing)]]} />
            ) : data.stats.frequencies ? (
              <KeyValue items={[["Distinct", num(data.stats.unique)], ["Mode", String(data.stats.mode)], ["Missing", num(data.stats.missing)], ["Entropy", num(data.stats.entropy, 3)]]} />
            ) : (
              <KeyValue items={[["From", String(data.stats.min).slice(0, 10)], ["To", String(data.stats.max).slice(0, 10)], ["Missing", num(data.stats.missing)]]} />
            )}
          </div>
        </>
      )}
    </Card>
  );
}

function ChartBuilder({ id, columns, numeric, categorical }: { id: number; columns: string[]; numeric: string[]; categorical: string[] }) {
  const [chart, setChart] = useState("bar");
  const [x, setX] = useState("");
  const [y, setY] = useState("");
  const [color, setColor] = useState("");
  const [agg, setAgg] = useState("sum");
  const [fig, setFig] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const needsY = chart === "scatter";
  async function build() {
    setBusy(true); setErr(null);
    try {
      const yy = chart === "box" ? x : chart === "histogram" || chart === "heatmap" ? null : y || null;
      setFig(await api(`/api/datasets/${id}/chart`, { body: { chart, x: x || null, y: yy, color: color || null, agg } }));
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <div className="grid gap-6 xl:grid-cols-4">
      <Card title="Configure">
        <div className="space-y-3">
          <Field label="Chart type"><Select value={chart} onChange={(e) => setChart(e.target.value)} options={[
            { value: "bar", label: "Bar (aggregate)" }, { value: "line", label: "Line (aggregate)" }, { value: "scatter", label: "Scatter" },
            { value: "histogram", label: "Histogram / distribution" }, { value: "box", label: "Box plot" }, { value: "heatmap", label: "Correlation heatmap" }]} /></Field>
          {chart !== "heatmap" && <Field label={chart === "box" ? "Value column" : "X axis"}><Select value={x} onChange={(e) => setX(e.target.value)} placeholder="Choose" options={chart === "box" ? numeric : columns} /></Field>}
          {["bar", "line", "scatter"].includes(chart) && (
            <Field label="Y axis" hint={chart !== "scatter" ? "Leave empty to count rows" : undefined}><Select value={y} onChange={(e) => setY(e.target.value)} placeholder={chart === "scatter" ? "Choose" : "(row count)"} options={numeric} /></Field>
          )}
          {["bar", "line"].includes(chart) && y && <Field label="Aggregation"><Select value={agg} onChange={(e) => setAgg(e.target.value)} options={["sum", "mean", "median", "count", "min", "max"]} /></Field>}
          {["scatter", "box"].includes(chart) && <Field label={chart === "box" ? "Group by" : "Colour by"}><Select value={color} onChange={(e) => setColor(e.target.value)} placeholder="None" options={categorical} /></Field>}
          <Button variant="primary" className="w-full" loading={busy} onClick={build} disabled={chart !== "heatmap" && (!x || (needsY && !y))}>Build chart</Button>
        </div>
      </Card>
      <Card className="xl:col-span-3" title="Chart">
        <ErrorBox error={err} />
        {fig ? <Plot figure={fig} height={440} /> : <p className="py-16 text-center text-sm text-muted">Choose columns and build a chart.</p>}
      </Card>
    </div>
  );
}
