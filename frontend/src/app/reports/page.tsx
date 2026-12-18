"use client";

import { FileDown, FileText, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Plot } from "@/components/Plot";
import { Badge, Button, Card, DataTable, Empty, ErrorBox, Field, Input, MultiSelect, PageHeader, Select, Spinner, cx, useToast } from "@/components/ui";
import { api, download } from "@/lib/api";
import { when } from "@/lib/format";
import { useLoad } from "@/lib/hooks";
import { useApp } from "@/lib/store";

const SECTIONS = ["overview", "quality", "statistics", "eda", "correlations", "ml", "predictions", "explanations", "insights", "recommendations", "limitations"];

export default function ReportsPage() {
  const { datasets, datasetId } = useApp();
  const list = useLoad<any[]>(() => api("/api/reports"), []);
  const [sel, setSel] = useState<number | null>(null);
  const [ds, setDs] = useState("");
  const [title, setTitle] = useState("");
  const [sections, setSections] = useState<string[]>(SECTIONS);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<unknown>(null);
  useEffect(() => { if (sel === null && list.data?.length) setSel(list.data[0].id); }, [list.data, sel]);

  async function create() {
    setBusy(true); setErr(null);
    try {
      const r = await api("/api/reports", { body: { dataset_id: Number(ds || datasetId), title: title || null, sections } });
      await list.reload(); setSel(r.id);
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <>
      <PageHeader title="Automated Reports" description="Assemble a professional report from executed analyses — executive summary, quality, statistics, EDA, models, forecasts, explanations, recommendations and limitations — and export it." />
      <div className="grid gap-6 xl:grid-cols-[340px_1fr]">
        <div className="space-y-6">
          <Card title="New report">
            <div className="space-y-3">
              <Field label="Dataset"><Select value={ds || String(datasetId ?? "")} onChange={(e) => setDs(e.target.value)} options={datasets.map((d) => ({ value: d.id, label: d.name }))} /></Field>
              <Field label="Title"><Input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Analytical report — …" /></Field>
              <Field label="Sections" hint="Sections without underlying analyses are listed under limitations"><MultiSelect options={SECTIONS} value={sections} onChange={setSections} /></Field>
              <Button variant="primary" className="w-full" loading={busy} onClick={create} disabled={!datasets.length} icon={<FileText className="h-4 w-4" />}>Generate report</Button>
              <ErrorBox error={err} />
            </div>
          </Card>
          <Card title="Reports" pad={false}>
            {(list.data ?? []).length === 0 ? <p className="p-5 text-sm text-muted">No reports yet.</p> : (
              <ul className="divide-y divide-line">
                {list.data!.map((r) => (
                  <li key={r.id}><button onClick={() => setSel(r.id)} className={cx("w-full px-5 py-2.5 text-left hover:bg-canvas", sel === r.id && "bg-navy-50/60")}>
                    <div className="truncate text-sm font-medium">{r.title}</div>
                    <div className="text-xs text-muted">{r.sections} sections · {when(r.created_at)}</div>
                  </button></li>
                ))}
              </ul>
            )}
          </Card>
        </div>
        <div>{sel ? <ReportView id={sel} onDeleted={() => { setSel(null); list.reload(); }} /> : <Empty icon={<FileText className="h-8 w-8" />} title="No report selected">Run analyses (EDA, statistics, ML, forecasts, insights) — or the Autonomous Analyst — then generate a report.</Empty>}</div>
      </div>
    </>
  );
}

function ReportView({ id, onDeleted }: { id: number; onDeleted: () => void }) {
  const { data, error, loading } = useLoad<any>(() => api(`/api/reports/${id}`), [id]);
  const toast = useToast();
  const [exporting, setExporting] = useState<string | null>(null);
  async function exp(fmt: string) {
    setExporting(fmt);
    try { await download(`/api/reports/${id}/export?format=${fmt}`, `report.${fmt}`); } catch (e) { toast((e as Error).message, "bad"); } finally { setExporting(null); }
  }
  async function del() {
    if (!window.confirm("Delete this report?")) return;
    await api(`/api/reports/${id}`, { method: "DELETE" }); onDeleted();
  }
  if (loading && !data) return <Spinner />;
  if (error) return <ErrorBox error={error} />;
  if (!data) return null;
  const c = data.content;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-end gap-2">
        {["pdf", "pptx", "xlsx", "csv"].map((f) => <Button key={f} size="sm" loading={exporting === f} icon={<FileDown className="h-3.5 w-3.5" />} onClick={() => exp(f)}>{f.toUpperCase()}</Button>)}
        <Button size="sm" variant="danger" icon={<Trash2 className="h-3.5 w-3.5" />} onClick={del}>Delete</Button>
      </div>
      <article className="animate-in rounded-xl border border-line bg-surface px-10 py-9">
        <div className="text-xs uppercase tracking-wider text-faint">Analytical report · {when(c.generated_at)}</div>
        <h1 className="mt-1 text-2xl font-semibold tracking-tight text-navy">{c.title}</h1>
        <section className="mt-6 rounded-lg bg-navy-50 p-5">
          <h2 className="text-sm font-semibold text-navy">Executive summary</h2>
          <p className="mt-1.5 text-sm leading-relaxed text-ink-2">{c.executive_summary}</p>
        </section>
        {c.agent_trace && (
          <section className="mt-6">
            <h2 className="text-base font-semibold">Autonomous workflow</h2>
            <ul className="mt-2 space-y-1 text-sm">
              {c.agent_trace.map((t: any) => <li key={t.agent}><Badge tone={t.status === "succeeded" ? "ok" : t.status === "failed" ? "bad" : "neutral"}>{t.status}</Badge> <span className="font-medium">{t.agent}</span> — <span className="text-ink-2">{t.summary}</span></li>)}
            </ul>
          </section>
        )}
        {c.sections.map((s: any) => (
          <section key={s.id} className="mt-8 border-t border-line pt-6">
            <h2 className="text-base font-semibold">{s.title}</h2>
            {s.text && <p className="mt-2 text-sm leading-relaxed text-ink-2">{s.text}</p>}
            {s.figure && <div className="mt-3"><Plot figure={s.figure} height={320} /></div>}
            {s.table?.rows?.length > 0 && <div className="mt-3"><DataTable columns={s.table.columns} rows={s.table.rows} maxHeight={340} numberAlign={false} /></div>}
          </section>
        ))}
        {c.validation?.length > 0 && (
          <section className="mt-8 border-t border-line pt-6">
            <h2 className="text-base font-semibold">Validation checks</h2>
            <DataTable columns={["Check", "Result", "Detail"]} rows={c.validation.map((v: any) => [v.check, v.passed ? "passed" : v.severity, v.detail])} numberAlign={false} />
          </section>
        )}
      </article>
    </div>
  );
}
