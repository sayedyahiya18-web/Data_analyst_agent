"use client";

import { useEffect, useState } from "react";
import { ModelSelect, useModels } from "@/components/ModelPicker";
import { NeedDataset } from "@/components/NeedDataset";
import { ChartCard, Plot } from "@/components/Plot";
import {
  Alert, Badge, Button, Card, DataTable, ErrorBox, Field, Input, KeyValue, PageHeader, Progress, Select, Spinner, Tabs,
} from "@/components/ui";
import { api } from "@/lib/api";
import { num, when } from "@/lib/format";
import { useJob, useLoad, useSchema } from "@/lib/hooks";

export default function ExplainPage() {
  return (
    <>
      <PageHeader title="Explainable AI" description="Understand what drives a model globally (SHAP), why it made an individual prediction (SHAP or LIME), and whether it treats groups differently." />
      <NeedDataset>{(id) => <Explain id={id} />}</NeedDataset>
    </>
  );
}

function Explain({ id }: { id: number }) {
  const { models, loading } = useModels(id, ["classification", "regression"]);
  const [mid, setMid] = useState<number | null>(null);
  const [tab, setTab] = useState<"global" | "local" | "bias">("global");
  useEffect(() => { setMid(models[0]?.id ?? null); }, [models.length, id]); // eslint-disable-line react-hooks/exhaustive-deps
  if (loading && !models.length) return <Spinner />;
  if (!models.length) return <Alert tone="info" title="No supervised models">Train a classification or regression model in ML Studio to explain it here.</Alert>;
  return (
    <>
      <div className="mb-4 max-w-xl"><Field label="Model"><ModelSelect models={models} value={mid} onChange={setMid} /></Field></div>
      <Tabs value={tab} onChange={setTab} tabs={[{ id: "global", label: "Global importance" }, { id: "local", label: "Individual prediction" }, { id: "bias", label: "Bias audit" }]} />
      {mid && tab === "global" && <Global mid={mid} />}
      {mid && tab === "local" && <Local mid={mid} />}
      {mid && tab === "bias" && <Bias mid={mid} datasetId={id} />}
    </>
  );
}

function Global({ mid }: { mid: number }) {
  const latest = useLoad<any>(() => api(`/api/explain/latest/${mid}`), [mid]);
  const job = useJob();
  async function run() {
    const done = await job.start(() => api("/api/explain/global", { body: { model_id: mid, n: 400 } }));
    if (done) latest.reload();
  }
  const r = latest.data?.result;
  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <span className="text-sm text-muted">{latest.data ? `Computed ${when(latest.data.created_at)} on ${r.n_samples} sampled rows` : "Not computed yet"}</span>
        <Button variant="primary" loading={job.running} onClick={run}>{r ? "Recompute SHAP" : "Compute SHAP values"}</Button>
      </div>
      {job.running && <Card><Progress value={job.job?.progress ?? 0.1} label={job.job?.message || "Queued"} /></Card>}
      <ErrorBox error={job.error || latest.error} />
      {r && (
        <>
          <Card title={`What drives the ${r.explained_output}`}><p className="text-sm leading-relaxed text-ink-2">{r.summary}</p></Card>
          <div className="grid gap-4 lg:grid-cols-2">{r.charts.map((c: any) => <ChartCard key={c.id} title={c.title} figure={c.figure} />)}</div>
          <Card title="Feature importance table" pad={false}><div className="p-4">
            <DataTable columns={["Feature", "Mean |SHAP|", "Mean SHAP", "Direction (corr. value↔impact)"]}
              rows={r.importance.map((i: any) => [i.feature, i.mean_abs_shap, i.mean_shap, i.direction ?? null])} />
          </div></Card>
        </>
      )}
    </div>
  );
}

function Local({ mid }: { mid: number }) {
  const [idx, setIdx] = useState("0");
  const [method, setMethod] = useState("shap");
  const [r, setR] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  async function run() {
    setBusy(true); setErr(null);
    try { setR(await api("/api/explain/local", { body: { model_id: mid, row_index: Number(idx), method } })); } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <div className="grid gap-6 xl:grid-cols-[320px_1fr]">
      <Card title="Choose a record">
        <div className="space-y-3">
          <Field label="Row index (training data)"><Input type="number" min={0} value={idx} onChange={(e) => setIdx(e.target.value)} /></Field>
          <Field label="Method" hint="SHAP: exact additive attributions. LIME: local linear surrogate."><Select value={method} onChange={(e) => setMethod(e.target.value)} options={[{ value: "shap", label: "SHAP" }, { value: "lime", label: "LIME" }]} /></Field>
          <Button variant="primary" className="w-full" loading={busy} onClick={run}>Explain</Button>
          <ErrorBox error={err} />
        </div>
      </Card>
      <div className="space-y-6">
        {r ? (
          <>
            <Card title="Prediction" actions={<Badge tone="navy">{r.method}</Badge>}>
              <div className="flex flex-wrap gap-6">
                <div><div className="text-xs text-muted">Predicted</div><div className="text-2xl font-semibold text-navy">{typeof r.prediction === "number" ? num(r.prediction) : String(r.prediction)}</div></div>
                {r.actual !== undefined && <div><div className="text-xs text-muted">Actual</div><div className="text-2xl font-semibold">{String(r.actual)}</div></div>}
                {r.base_value != null && <div><div className="text-xs text-muted">Baseline (average output)</div><div className="text-2xl font-semibold text-muted">{num(r.base_value, 3)}</div></div>}
                {r.local_fit_r2 != null && <div><div className="text-xs text-muted">LIME local fit R²</div><div className="text-2xl font-semibold text-muted">{num(r.local_fit_r2, 3)}</div></div>}
              </div>
              <p className="mt-3 text-sm text-ink-2">{r.explanation}</p>
            </Card>
            <Card title="Feature contributions" subtitle="Navy pushes the prediction up, copper pulls it down"><Plot figure={r.chart} /></Card>
            <Card title="Input values"><KeyValue items={Object.entries(r.row ?? {}).map(([k, v]) => [k, String(v)])} /></Card>
          </>
        ) : <Card><p className="py-12 text-center text-sm text-muted">Pick a row to see which features pushed its prediction up or down.</p></Card>}
      </div>
    </div>
  );
}

function Bias({ mid, datasetId }: { mid: number; datasetId: number }) {
  const schema = useSchema(datasetId);
  const [attr, setAttr] = useState("");
  const [r, setR] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  async function run() {
    setBusy(true); setErr(null);
    try { setR(await api("/api/explain/bias", { body: { model_id: mid, attribute: attr || null } })); } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <div className="space-y-6">
      <Card title="Fairness audit">
        <div className="flex flex-wrap items-end gap-3">
          <Field label="Sensitive attribute" hint="Empty = auto-detect (gender, age, race, …)" className="min-w-[260px]"><Select value={attr} onChange={(e) => setAttr(e.target.value)} placeholder="Auto-detect" options={schema.columns} /></Field>
          <Button variant="primary" loading={busy} onClick={run}>Run audit</Button>
        </div>
      </Card>
      <ErrorBox error={err} />
      {r && (
        <>
          <Alert tone="info">{r.summary}</Alert>
          {r.attributes.map((a: any) => (
            <Card key={a.attribute} title={a.attribute} actions={a.flag ? <Badge tone="bad">potential bias</Badge> : <Badge tone="ok">within threshold</Badge>}>
              <p className="mb-3 text-sm text-ink-2">{a.note}</p>
              <DataTable columns={Object.keys(a.groups[0])} rows={a.groups.map((g: any) => Object.values(g))} />
            </Card>
          ))}
        </>
      )}
    </div>
  );
}
