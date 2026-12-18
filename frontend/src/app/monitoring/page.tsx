"use client";

import { Activity, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { ModelSelect, useModels } from "@/components/ModelPicker";
import { Plot } from "@/components/Plot";
import { Alert, Badge, Button, Card, DataTable, ErrorBox, Field, Modal, PageHeader, Progress, Select, severityTone } from "@/components/ui";
import { api } from "@/lib/api";
import { num, when } from "@/lib/format";
import { useJob, useLoad } from "@/lib/hooks";
import { useApp } from "@/lib/store";

export default function MonitoringPage() {
  const { datasets, datasetId } = useApp();
  const { models } = useModels(null, ["classification", "regression", "clustering"]);
  const records = useLoad<any[]>(() => api("/api/monitoring/records"), []);
  const [mid, setMid] = useState<number | null>(null);
  const [dsId, setDsId] = useState<string>("");
  const [qualityDs, setQualityDs] = useState<string>("");
  const [detail, setDetail] = useState<any>(null);
  const [qBusy, setQBusy] = useState(false);
  const [qErr, setQErr] = useState<unknown>(null);
  const job = useJob();
  const dsOpts = datasets.map((d) => ({ value: d.id, label: `${d.name} (v${d.current_version})` }));

  async function checkModel() {
    const done = await job.start(() => api("/api/monitoring/model", { body: { model_id: mid, dataset_id: Number(dsId) } }));
    if (done) {
      records.reload();
      const latest = await api<any[]>("/api/monitoring/records?limit=1");
      setDetail(latest[0]);
    }
  }
  async function checkQuality() {
    setQBusy(true); setQErr(null);
    try {
      const r = await api("/api/monitoring/quality", { body: { dataset_id: Number(qualityDs || datasetId) } });
      records.reload();
      setDetail({ kind: "data_quality", status: r.status, summary: r.summary, details: r });
    } catch (e) { setQErr(e); } finally { setQBusy(false); }
  }

  return (
    <>
      <PageHeader title="Model Monitoring" description="Detect data drift (PSI, KS), prediction drift and concept drift (performance decay) against each model's training baseline; track data quality across dataset versions." />
      <div className="mb-6 grid gap-6 lg:grid-cols-2">
        <Card title="Drift & performance check" subtitle="Score new data against a model's training baseline. If the new data contains the target, performance is re-evaluated.">
          <div className="space-y-3">
            <Field label="Model"><ModelSelect models={models} value={mid} onChange={setMid} /></Field>
            <Field label="New / current data"><Select value={dsId} onChange={(e) => setDsId(e.target.value)} placeholder="Choose dataset" options={dsOpts} /></Field>
            <Button variant="primary" loading={job.running} disabled={!mid || !dsId} onClick={checkModel} icon={<Activity className="h-4 w-4" />}>Run check</Button>
            {job.running && <Progress value={job.job?.progress ?? 0.1} label={job.job?.message || "Queued"} />}
            <ErrorBox error={job.error} />
          </div>
        </Card>
        <Card title="Data quality check" subtitle="Compares a dataset's current version with the previous one (score, schema changes)">
          <div className="space-y-3">
            <Field label="Dataset"><Select value={qualityDs || String(datasetId ?? "")} onChange={(e) => setQualityDs(e.target.value)} options={dsOpts} /></Field>
            <Button loading={qBusy} onClick={checkQuality} icon={<ShieldCheck className="h-4 w-4" />} disabled={!datasets.length}>Check quality</Button>
            <ErrorBox error={qErr} />
          </div>
        </Card>
      </div>
      <Card title="Monitoring history" subtitle="Alerts appear on the Overview dashboard" pad={false}>
        {(records.data ?? []).length === 0 ? <p className="p-5 text-sm text-muted">No checks run yet.</p> : (
          <table className="w-full text-sm">
            <thead className="bg-canvas text-xs text-muted"><tr>{["Status", "Type", "Summary", "Model", "When", ""].map((h) => <th key={h} className="px-4 py-2 text-left font-medium">{h}</th>)}</tr></thead>
            <tbody>
              {records.data!.map((r) => (
                <tr key={r.id} className="border-t border-line">
                  <td className="px-4 py-2"><Badge tone={severityTone(r.status)}>{r.status}</Badge></td>
                  <td className="px-4 py-2 text-muted">{r.kind.replace("_", " ")}</td>
                  <td className="max-w-xl px-4 py-2 text-ink-2">{r.summary}</td>
                  <td className="px-4 py-2 text-muted">{r.model_id ? `#${r.model_id}` : "—"}</td>
                  <td className="px-4 py-2 text-muted">{when(r.created_at)}</td>
                  <td className="px-4 py-2"><Button size="sm" variant="ghost" onClick={() => setDetail(r)}>Details</Button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>
      {detail && <DetailModal r={detail} onClose={() => setDetail(null)} />}
    </>
  );
}

function DetailModal({ r, onClose }: { r: any; onClose: () => void }) {
  const d = r.details;
  return (
    <Modal open wide title={`${r.kind.replace("_", " ")} — ${r.status}`} onClose={onClose}>
      <Alert tone={r.status === "ok" ? "ok" : r.status === "warning" ? "warn" : "bad"}>{r.summary}</Alert>
      {d.retrain_recommended && <div className="mt-3"><Alert tone="warn" title="Retraining recommended">Distributions or performance have shifted materially since training. Retrain on recent data in ML Studio.</Alert></div>}
      {d.chart && <div className="mt-4"><Plot figure={d.chart} height={280} /></div>}
      {d.performance && (
        <div className="mt-4 text-sm">
          <div className="mb-1 font-medium">Performance on new labelled data</div>
          <DataTable columns={["Metric", "Current", "At training"]} rows={Object.entries(d.performance.current).map(([k, v]) => [k, v as number, d.performance.reference[k] ?? null])} />
        </div>
      )}
      {d.feature_drift && (
        <div className="mt-4">
          <div className="mb-1 text-sm font-medium">Feature drift (PSI &lt; 0.1 stable · 0.1–0.25 moderate · ≥ 0.25 significant)</div>
          <DataTable columns={["Feature", "Status", "PSI", "KS p-value", "Mean shift (SD)", "Missing now", "Unseen categories"]}
            rows={d.feature_drift.map((f: any) => [f.feature, f.status, f.psi, f.ks_p ?? null, f.mean_shift_sd ?? null, f.missing_current != null ? `${(f.missing_current * 100).toFixed(1)}%` : null, (f.unseen_categories ?? []).join(", ")])} maxHeight={300} />
        </div>
      )}
      {d.issues && (
        <div className="mt-4">
          <div className="mb-1 text-sm font-medium">Quality issues (score {num(d.score)}{d.previous_score != null ? `, previous ${num(d.previous_score)}` : ""})</div>
          <DataTable columns={["Severity", "Column", "Issue"]} rows={d.issues.map((i: any) => [i.severity, i.column ?? "—", i.message])} maxHeight={260} />
        </div>
      )}
    </Modal>
  );
}
