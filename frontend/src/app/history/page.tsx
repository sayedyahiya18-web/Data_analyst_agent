"use client";

import { Trash2 } from "lucide-react";
import { useState } from "react";
import { Plot } from "@/components/Plot";
import { Badge, Button, Card, DataTable, ErrorBox, Markdown, Modal, PageHeader, Select, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { KIND_LABELS, when } from "@/lib/format";
import { useLoad } from "@/lib/hooks";
import { useApp } from "@/lib/store";

export default function HistoryPage() {
  const { datasets } = useApp();
  const [kind, setKind] = useState("");
  const [ds, setDs] = useState("");
  const [page, setPage] = useState(0);
  const [open, setOpen] = useState<number | null>(null);
  const limit = 50;
  const q = new URLSearchParams({ limit: String(limit), offset: String(page * limit) });
  if (kind) q.set("kind", kind);
  if (ds) q.set("dataset_id", ds);
  const { data, error, loading, reload } = useLoad<any>(() => api(`/api/history?${q}`), [kind, ds, page]);

  async function del(id: number) {
    if (!window.confirm("Delete this analysis record?")) return;
    await api(`/api/history/${id}`, { method: "DELETE" }); reload();
  }
  return (
    <>
      <PageHeader title="Analysis History" description="Every analysis run is persisted with its parameters, dataset version and full results, so work is reproducible and auditable." />
      <Card pad={false}>
        <div className="flex flex-wrap items-center gap-3 border-b border-line px-4 py-3">
          <Select className="w-48" value={kind} onChange={(e) => { setKind(e.target.value); setPage(0); }} placeholder="All types" options={Object.entries(KIND_LABELS).map(([v, l]) => ({ value: v, label: l }))} />
          <Select className="w-64" value={ds} onChange={(e) => { setDs(e.target.value); setPage(0); }} placeholder="All datasets" options={datasets.map((d) => ({ value: d.id, label: d.name }))} />
          {data && <span className="ml-auto text-xs text-muted">{data.total} records</span>}
        </div>
        <ErrorBox error={error} />
        {loading && !data ? <div className="px-5"><Spinner /></div> : (
          <table className="w-full text-sm">
            <thead className="bg-canvas text-xs text-muted"><tr>{["Type", "Title", "Dataset", "When", ""].map((h) => <th key={h} className="px-4 py-2 text-left font-medium">{h}</th>)}</tr></thead>
            <tbody>
              {data?.items.map((a: any) => (
                <tr key={a.id} className="border-t border-line hover:bg-canvas/60">
                  <td className="px-4 py-2"><Badge tone={a.kind === "agent_run" ? "teal" : "neutral"}>{KIND_LABELS[a.kind] ?? a.kind}</Badge></td>
                  <td className="max-w-lg truncate px-4 py-2"><button className="text-left text-ink hover:text-navy" onClick={() => setOpen(a.id)}>{a.title}</button></td>
                  <td className="px-4 py-2 text-muted">{a.dataset_name ?? "—"}{a.dataset_version ? ` · v${a.dataset_version}` : ""}</td>
                  <td className="px-4 py-2 text-muted">{when(a.created_at)}</td>
                  <td className="px-4 py-2 text-right"><button onClick={() => del(a.id)} className="p-1 text-faint hover:text-bad"><Trash2 className="h-4 w-4" /></button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {data && data.total > limit && (
          <div className="flex justify-end gap-2 border-t border-line px-4 py-2">
            <Button size="sm" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</Button>
            <Button size="sm" disabled={(page + 1) * limit >= data.total} onClick={() => setPage(page + 1)}>Next</Button>
          </div>
        )}
      </Card>
      {open && <Detail id={open} onClose={() => setOpen(null)} />}
    </>
  );
}

function Detail({ id, onClose }: { id: number; onClose: () => void }) {
  const { data, error, loading } = useLoad<any>(() => api(`/api/history/${id}`), [id]);
  const r = data?.result;
  return (
    <Modal open wide title={data?.title ?? "Analysis"} onClose={onClose}>
      {loading && <Spinner />}
      <ErrorBox error={error} />
      {data && (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-2 text-xs text-muted">
            <Badge>{KIND_LABELS[data.kind] ?? data.kind}</Badge>
            <span>{when(data.created_at)}</span>
            {data.dataset_version && <span>dataset v{data.dataset_version}</span>}
          </div>
          {r.answer && <Markdown text={r.answer} />}
          {(r.interpretation || r.summary || r.documentation) && <p className="text-sm text-ink-2">{r.interpretation || r.summary || r.documentation}</p>}
          {r.code && <pre className="max-h-48 overflow-auto rounded-lg bg-[#0f1b2d] p-3 text-xs text-[#d6e2f0]">{r.code}</pre>}
          {(r.chart || r.figure) && <Plot figure={r.chart || r.figure} height={300} />}
          {r.findings && <ul className="list-inside list-disc space-y-1 text-sm text-ink-2">{r.findings.slice(0, 10).map((f: any, i: number) => <li key={i}><b>{f.title}.</b> {f.explanation}</li>)}</ul>}
          {r.insights && <ul className="list-inside list-disc space-y-1 text-sm text-ink-2">{r.insights.map((f: any) => <li key={f.id}><b>{f.title}.</b> {f.explanation}</li>)}</ul>}
          {r.trace && (
            <DataTable columns={["Agent", "Status", "Summary"]} rows={r.trace.map((t: any) => [t.agent, t.status, t.summary])} numberAlign={false} />
          )}
          {r.log && <DataTable columns={["Operation", "Column", "Detail"]} rows={r.log.map((l: any) => [l.op, l.column ?? "—", l.detail])} numberAlign={false} />}
          <details className="text-xs">
            <summary className="cursor-pointer text-muted">Parameters & raw result (JSON)</summary>
            <pre className="mt-2 max-h-80 overflow-auto rounded-lg bg-canvas p-3">{JSON.stringify({ params: data.params, result: r }, (k, v) => (k === "figure" || k === "chart" || k === "charts" ? "[chart]" : v), 2)}</pre>
          </details>
        </div>
      )}
    </Modal>
  );
}
