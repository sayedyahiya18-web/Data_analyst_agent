"use client";

import { BarChart3, Play } from "lucide-react";
import { useState } from "react";
import { NeedDataset } from "@/components/NeedDataset";
import { ChartCard } from "@/components/Plot";
import {
  Badge, Button, Card, DataTable, Empty, ErrorBox, PageHeader, Progress, Spinner, Stat, Tabs, severityTone,
} from "@/components/ui";
import { api } from "@/lib/api";
import { num, pval, when } from "@/lib/format";
import { useJob, useLoad } from "@/lib/hooks";
import { useApp } from "@/lib/store";

export default function EdaPage() {
  return (
    <>
      <PageHeader title="Exploratory Data Analysis" description="Automated descriptive statistics, distributions, correlations, group differences, trends and anomalies — each with a written explanation." />
      <NeedDataset>{(id) => <Eda id={id} />}</NeedDataset>
    </>
  );
}

function Eda({ id }: { id: number }) {
  const { dataset } = useApp();
  const latest = useLoad<any>(() => api(`/api/eda/${id}/latest`), [id, dataset?.current_version]);
  const job = useJob();
  const [tab, setTab] = useState("findings");
  const [group, setGroup] = useState("all");

  async function run() {
    const done = await job.start(() => api(`/api/eda/${id}/run`, { body: {} }));
    if (done) latest.reload();
  }

  const r = latest.data?.result;
  const groups = r ? Array.from(new Set<string>(r.charts.map((c: any) => c.group ?? "other"))) : [];
  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div className="text-sm text-muted">{latest.data ? `Last run ${when(latest.data.created_at)} on version ${latest.data.version}` : "No EDA has been run on this version yet."}</div>
        <Button variant="primary" icon={<Play className="h-4 w-4" />} loading={job.running} onClick={run}>{r ? "Re-run analysis" : "Run EDA"}</Button>
      </div>
      {job.running && <Card><Progress value={job.job?.progress ?? 0.05} label={job.job?.message || "Queued"} /></Card>}
      <ErrorBox error={job.error || latest.error} />
      {latest.loading && !r && <Spinner />}
      {!r && !latest.loading && !job.running && (
        <Empty icon={<BarChart3 className="h-8 w-8" />} title="Run the automated EDA" action={<Button variant="primary" onClick={run}>Run EDA</Button>}>
          Computes statistics for every column, detects correlations, skewness, outliers, group differences, trends and multivariate anomalies.
        </Empty>
      )}
      {r && (
        <>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-6">
            <Stat label="Rows" value={num(r.overview.rows)} />
            <Stat label="Columns" value={r.overview.columns} />
            <Stat label="Numeric" value={r.overview.numeric} />
            <Stat label="Categorical" value={r.overview.categorical} />
            <Stat label="Missing cells" value={num(r.overview.missing_cells)} tone={r.overview.missing_cells ? "warn" : undefined} />
            <Stat label="Duplicate rows" value={num(r.overview.duplicate_rows)} tone={r.overview.duplicate_rows ? "warn" : undefined} />
          </div>
          <Tabs value={tab} onChange={setTab} tabs={[
            { id: "findings", label: "Findings", count: r.findings.length }, { id: "charts", label: "Charts", count: r.charts.length },
            { id: "numeric", label: "Numeric statistics" }, { id: "categorical", label: "Categorical" },
            { id: "correlations", label: "Correlations" }, ...(r.anomalies ? [{ id: "anomalies", label: "Anomalies" }] : [])]} />

          {tab === "findings" && (
            <div className="grid gap-3 lg:grid-cols-2">
              {r.findings.map((f: any, i: number) => (
                <Card key={i}>
                  <div className="flex items-start gap-2">
                    <Badge tone={severityTone(f.severity)}>{f.severity}</Badge>
                    <Badge>{f.type}</Badge>
                  </div>
                  <div className="mt-2 text-sm font-semibold text-ink">{f.title}</div>
                  <p className="mt-1 text-sm leading-relaxed text-ink-2">{f.explanation}</p>
                  {f.columns?.length > 0 && <div className="mt-2 text-xs text-faint">Variables: {f.columns.join(", ")}</div>}
                </Card>
              ))}
              {!r.findings.length && <p className="text-sm text-muted">No notable findings.</p>}
            </div>
          )}
          {tab === "charts" && (
            <>
              <div className="flex flex-wrap gap-1.5">
                {["all", ...groups].map((g) => (
                  <button key={g} onClick={() => setGroup(g)} className={`rounded-md border px-2.5 py-1 text-xs capitalize ${group === g ? "border-navy bg-navy-50 text-navy" : "border-line text-ink-2 hover:bg-surface"}`}>{g}</button>
                ))}
              </div>
              <div className="grid gap-4 lg:grid-cols-2">
                {r.charts.filter((c: any) => group === "all" || (c.group ?? "other") === group).map((c: any) => (
                  <div key={c.id} className={c.group === "pair" || c.group === "correlation" ? "lg:col-span-2" : ""}><ChartCard title={c.title} figure={c.figure} /></div>
                ))}
              </div>
            </>
          )}
          {tab === "numeric" && (
            <Card pad={false}><div className="p-4">
              <DataTable maxHeight={560} columns={["Column", "Count", "Mean", "Median", "Mode", "Std", "Variance", "Min", "Q1", "Q3", "Max", "P5", "P95", "Skew", "Kurtosis", "Outliers"]}
                rows={r.numeric.map((s: any) => [s.column, s.count, s.mean, s.median, s.mode, s.std, s.variance, s.min, s.q1, s.q3, s.max, s.p05, s.p95, s.skewness, s.kurtosis, s.outliers ?? null])} />
            </div></Card>
          )}
          {tab === "categorical" && (
            <div className="grid gap-4 lg:grid-cols-3">
              {r.categorical.map((c: any) => (
                <Card key={c.column} title={c.column} subtitle={`${c.unique} distinct · ${c.missing} missing`}>
                  <ul className="space-y-1.5">
                    {c.frequencies.map((f: any) => (
                      <li key={String(f.value)} className="text-sm">
                        <div className="flex justify-between"><span className="truncate text-ink-2">{String(f.value)}</span><span className="tabular-nums text-muted">{num(f.count)} · {f.pct}%</span></div>
                        <div className="mt-0.5 h-1 rounded bg-line"><div className="h-1 rounded bg-teal" style={{ width: `${f.pct}%` }} /></div>
                      </li>
                    ))}
                  </ul>
                </Card>
              ))}
            </div>
          )}
          {tab === "correlations" && (
            <Card title="Strongest pairwise relationships" subtitle="|r| or |ρ| ≥ 0.3 · correlation does not imply causation" pad={false}>
              <div className="p-4">
                <DataTable columns={["Variable A", "Variable B", "Pearson r", "Spearman ρ", "p-value", "n"]}
                  rows={r.top_pairs.map((p: any) => [p.a, p.b, p.pearson, p.spearman, pval(p.p_value), p.n])} />
              </div>
            </Card>
          )}
          {tab === "anomalies" && r.anomalies && (
            <Card title={`${r.anomalies.n_flagged} rows flagged by Isolation Forest`} subtitle="Top 10 most unusual rows across all numeric variables" pad={false}>
              <div className="p-4">
                <DataTable columns={Object.keys(r.anomalies.top_rows[0] ?? {})} rows={r.anomalies.top_rows.map((row: any) => Object.values(row))} />
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
