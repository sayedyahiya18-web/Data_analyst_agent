"use client";

import { AlertTriangle, ArrowRight, BrainCircuit, Database, FileText, Sparkles } from "lucide-react";
import Link from "next/link";
import { Plot } from "@/components/Plot";
import { Badge, Button, Card, Empty, ErrorBox, PageHeader, Skeleton, Stat } from "@/components/ui";
import { api } from "@/lib/api";
import { KIND_LABELS, num, when } from "@/lib/format";
import { useLoad } from "@/lib/hooks";
import { useApp } from "@/lib/store";

export default function Dashboard() {
  const { user, setDatasetId } = useApp();
  const { data, error, loading } = useLoad<any>(() => api("/api/dashboard"), []);

  const kinds = data ? Object.entries(data.analyses_by_kind as Record<string, number>).sort((a, b) => b[1] - a[1]) : [];
  return (
    <>
      <PageHeader title={`Welcome${user?.full_name ? `, ${user.full_name.split(" ")[0]}` : ""}`}
        description="Overview of your datasets, models, analyses and monitoring alerts."
        actions={<Link href="/autonomous"><Button variant="primary" icon={<Sparkles className="h-4 w-4" />}>Run autonomous analysis</Button></Link>} />
      <ErrorBox error={error} />
      {loading && !data && <div className="grid grid-cols-2 gap-4 md:grid-cols-4">{[...Array(4)].map((_, i) => <Skeleton key={i} className="h-24" />)}</div>}
      {data && (
        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4 xl:grid-cols-6">
            <Stat label="Datasets" value={data.counts.datasets} hint={`${num(data.counts.rows)} rows total`} />
            <Stat label="Models" value={data.counts.models} />
            <Stat label="Analyses" value={data.counts.analyses} />
            <Stat label="Reports" value={data.counts.reports} />
            <Stat label="Running jobs" value={data.counts.running_jobs} />
            <Stat label="Pending approvals" value={data.counts.pending_versions} tone={data.counts.pending_versions ? "warn" : undefined} />
          </div>

          {data.counts.datasets === 0 ? (
            <Empty icon={<Database className="h-8 w-8" />} title="Start by adding data"
              action={<Link href="/workspace"><Button variant="primary">Open Data Workspace</Button></Link>}>
              Upload CSV, Excel, JSON or Parquet files, connect PostgreSQL, MySQL or MongoDB, or load a sample dataset.
            </Empty>
          ) : (
            <div className="grid gap-6 xl:grid-cols-3">
              <Card title="Recent datasets" className="xl:col-span-1" actions={<Link href="/workspace" className="text-xs text-navy hover:underline">All</Link>}>
                <ul className="divide-y divide-line">
                  {data.recent_datasets.map((d: any) => (
                    <li key={d.id} className="flex items-center justify-between py-2">
                      <Link href="/explorer" onClick={() => setDatasetId(d.id)}
                        className="truncate text-sm font-medium text-ink hover:text-navy">{d.name}</Link>
                      <span className="shrink-0 text-xs text-muted">v{d.version} · {when(d.updated_at)}</span>
                    </li>
                  ))}
                </ul>
              </Card>
              <Card title="Recent models" className="xl:col-span-1" actions={<Link href="/ml" className="text-xs text-navy hover:underline">ML Studio</Link>}>
                {data.recent_models.length ? (
                  <ul className="divide-y divide-line">
                    {data.recent_models.map((m: any) => (
                      <li key={m.id} className="py-2">
                        <div className="flex items-center justify-between">
                          <span className="truncate text-sm font-medium">{m.name}</span>
                          <Badge tone="navy">{m.task}</Badge>
                        </div>
                        <div className="mt-0.5 text-xs text-muted">
                          {m.algorithm} · {m.task === "classification" ? `AUC ${num(m.metrics.roc_auc ?? m.metrics.f1, 3)}`
                            : m.task === "regression" ? `R² ${num(m.metrics.r2, 3)}` : `silhouette ${num(m.metrics.silhouette, 3)}`}
                        </div>
                      </li>
                    ))}
                  </ul>
                ) : <EmptyLine icon={<BrainCircuit className="h-4 w-4" />} text="No models yet" href="/ml" />}
              </Card>
              <Card title="Monitoring alerts" className="xl:col-span-1" actions={<Link href="/monitoring" className="text-xs text-navy hover:underline">Monitoring</Link>}>
                {data.alerts.length ? (
                  <ul className="space-y-2">
                    {data.alerts.map((a: any) => (
                      <li key={a.id} className="flex gap-2 text-sm">
                        <AlertTriangle className={`mt-0.5 h-4 w-4 shrink-0 ${a.status === "alert" ? "text-bad" : "text-warn"}`} />
                        <div><div className="text-ink-2">{a.summary}</div><div className="text-xs text-faint">{when(a.created_at)}</div></div>
                      </li>
                    ))}
                  </ul>
                ) : <p className="text-sm text-muted">No open alerts. Run drift or quality checks from Model Monitoring.</p>}
              </Card>
              <Card title="Recent analyses" className="xl:col-span-2" actions={<Link href="/history" className="text-xs text-navy hover:underline">History</Link>}>
                {data.recent_analyses.length ? (
                  <ul className="divide-y divide-line">
                    {data.recent_analyses.map((a: any) => (
                      <li key={a.id} className="flex items-center justify-between gap-3 py-2">
                        <div className="flex min-w-0 items-center gap-2">
                          <Badge tone={a.kind === "agent_run" ? "teal" : "neutral"}>{KIND_LABELS[a.kind] ?? a.kind}</Badge>
                          <span className="truncate text-sm text-ink-2">{a.title}</span>
                        </div>
                        <span className="shrink-0 text-xs text-faint">{when(a.created_at)}</span>
                      </li>
                    ))}
                  </ul>
                ) : <EmptyLine icon={<FileText className="h-4 w-4" />} text="No analyses yet" href="/eda" />}
              </Card>
              <Card title="Analysis mix">
                {kinds.length ? (
                  <Plot height={220} figure={{
                    data: [{ type: "bar", orientation: "h", y: kinds.map(([k]) => KIND_LABELS[k] ?? k).reverse(),
                      x: kinds.map(([, v]) => v).reverse(), marker: { color: "#1e3a5f" } }],
                    layout: { margin: { l: 110, t: 8, b: 28 }, showlegend: false },
                  }} />
                ) : <p className="text-sm text-muted">Your analysis activity will appear here.</p>}
              </Card>
            </div>
          )}
        </div>
      )}
    </>
  );
}

function EmptyLine({ icon, text, href }: { icon: React.ReactNode; text: string; href: string }) {
  return (
    <Link href={href} className="flex items-center justify-between rounded-lg border border-dashed border-line px-3 py-3 text-sm text-muted hover:border-navy/40 hover:text-navy">
      <span className="flex items-center gap-2">{icon}{text}</span><ArrowRight className="h-4 w-4" />
    </Link>
  );
}
