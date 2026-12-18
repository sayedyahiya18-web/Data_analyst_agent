"use client";

import { Download } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { ModelSelect, useModels } from "@/components/ModelPicker";
import { NeedDataset } from "@/components/NeedDataset";
import { Plot } from "@/components/Plot";
import {
  Alert, Badge, Button, Card, DataTable, ErrorBox, Field, Input, KeyValue, MultiSelect, PageHeader, Progress, Select, Stat, Tabs,
} from "@/components/ui";
import { api, download } from "@/lib/api";
import { num } from "@/lib/format";
import { useJob, useLoad, useSchema } from "@/lib/hooks";

export default function PredictPage() {
  return (
    <>
      <PageHeader title="Prediction & Forecasting" description="Time-series forecasts with backtesting and prediction intervals, batch and single predictions with uncertainty, and anomaly/fraud detection." />
      <NeedDataset>{(id) => <Predict id={id} />}</NeedDataset>
    </>
  );
}

type Tab = "forecast" | "batch" | "single" | "anomaly" | "usecases";

function Predict({ id }: { id: number }) {
  const [tab, setTab] = useState<Tab>("forecast");
  return (
    <>
      <Tabs value={tab} onChange={setTab} tabs={[{ id: "forecast", label: "Forecasting" }, { id: "batch", label: "Batch prediction" },
        { id: "single", label: "Single prediction" }, { id: "anomaly", label: "Anomaly & fraud detection" }, { id: "usecases", label: "Use cases" }]} />
      {tab === "forecast" && <Forecast id={id} />}
      {tab === "batch" && <Batch id={id} />}
      {tab === "single" && <Single id={id} />}
      {tab === "anomaly" && <Anomaly id={id} />}
      {tab === "usecases" && <UseCases go={setTab} />}
    </>
  );
}

function Forecast({ id }: { id: number }) {
  const schema = useSchema(id);
  const [dateCol, setDateCol] = useState("");
  const [valueCol, setValueCol] = useState("");
  const [horizon, setHorizon] = useState("12");
  const [freq, setFreq] = useState("");
  const [agg, setAgg] = useState("sum");
  const job = useJob();
  const [res, setRes] = useState<any>(null);
  useEffect(() => { setDateCol(schema.datetime[0] ?? ""); setValueCol(schema.numeric.find((c) => /revenue|sales|amount|units|demand/i.test(c)) ?? schema.numeric[0] ?? ""); setRes(null); }, [schema.data]); // eslint-disable-line react-hooks/exhaustive-deps

  async function run() {
    setRes(null);
    const done = await job.start(() => api("/api/predict/forecast", { body: { dataset_id: id, date_col: dateCol, value_col: valueCol, horizon: Number(horizon), freq: freq || null, agg } }));
    if (done) setRes((await api(`/api/history/${done.result.analysis_id}`)).result);
  }
  if (schema.data && !schema.datetime.length)
    return <Alert tone="info" title="No date column detected">Forecasting needs a date/time column. Convert a column to datetime in the Cleaning Studio.</Alert>;
  return (
    <div className="grid gap-6 xl:grid-cols-[320px_1fr]">
      <Card title="Forecast settings">
        <div className="space-y-3">
          <Field label="Date column"><Select value={dateCol} onChange={(e) => setDateCol(e.target.value)} options={schema.datetime} /></Field>
          <Field label="Value to forecast"><Select value={valueCol} onChange={(e) => setValueCol(e.target.value)} options={schema.numeric} /></Field>
          <Field label="Aggregate per period"><Select value={agg} onChange={(e) => setAgg(e.target.value)} options={["sum", "mean", "count", "max", "min"]} /></Field>
          <Field label="Frequency"><Select value={freq} onChange={(e) => setFreq(e.target.value)} options={[{ value: "", label: "Auto" }, { value: "D", label: "Daily" }, { value: "W", label: "Weekly" }, { value: "MS", label: "Monthly" }, { value: "QS", label: "Quarterly" }]} /></Field>
          <Field label="Horizon (periods)"><Input type="number" min={1} max={365} value={horizon} onChange={(e) => setHorizon(e.target.value)} /></Field>
          <Button variant="primary" className="w-full" loading={job.running} onClick={run} disabled={!dateCol || !valueCol}>Generate forecast</Button>
          {job.running && <Progress value={job.job?.progress ?? 0.05} label={job.job?.message || "Queued"} />}
          <ErrorBox error={job.error} />
        </div>
      </Card>
      <div className="space-y-6">
        {!res && !job.running && <Card><p className="py-12 text-center text-sm text-muted">Holt-Winters and SARIMA models are backtested on recent history; the best one is refit and used to forecast.</p></Card>}
        {res && (
          <>
            <Card title={`${res.model} · ${res.frequency_name} forecast`} actions={<Badge tone="teal">predicted</Badge>}>
              <p className="text-sm leading-relaxed text-ink-2">{res.summary}</p>
              <div className="mt-3"><Plot figure={res.chart} height={380} /></div>
            </Card>
            <div className="grid gap-6 lg:grid-cols-2">
              <Card title="Backtest (held-out recent periods)" pad={false}><div className="p-4">
                <DataTable columns={["Model", "MAE", "RMSE", "MAPE", "Interval coverage"]}
                  rows={res.backtest.map((b: any) => [b.model, b.mae, b.rmse, b.mape != null ? `${(b.mape * 100).toFixed(1)}%` : "—", `${(b.coverage * 100).toFixed(0)}%`])} />
                <p className="mt-2 text-xs text-muted">Naive (last value) MAE: {num(res.naive_mae)}</p>
              </div></Card>
              <Card title="Forecast values" pad={false}><div className="p-4">
                <DataTable columns={["Period", "Forecast", "Lower", "Upper"]} rows={res.forecast.map((f: any) => [f.date, f.prediction, f.lower, f.upper])} maxHeight={300} />
              </div></Card>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function Batch({ id }: { id: number }) {
  const { models } = useModels(id, ["classification", "regression", "clustering"]);
  const [mid, setMid] = useState<number | null>(null);
  const [interval, setInterval] = useState("0.9");
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (!mid && models.length) setMid(models[0].id); }, [models, mid]);
  async function run() {
    setBusy(true); setErr(null);
    try { setRes(await api("/api/predict/batch", { body: { model_id: mid, dataset_id: id, interval: Number(interval) } })); } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <div className="space-y-6">
      <Card title="Score the current dataset">
        <div className="flex flex-wrap items-end gap-3">
          <Field label="Model" className="min-w-[320px] flex-1"><ModelSelect models={models} value={mid} onChange={setMid} /></Field>
          <Field label="Prediction interval"><Select value={interval} onChange={(e) => setInterval(e.target.value)} options={[{ value: "0.8", label: "80%" }, { value: "0.9", label: "90%" }, { value: "0.95", label: "95%" }]} /></Field>
          <Button variant="primary" loading={busy} onClick={run} disabled={!mid}>Predict</Button>
          {res && <Button icon={<Download className="h-4 w-4" />} onClick={() => download("/api/predict/batch/download", "predictions.csv", { method: "POST", body: { model_id: mid, dataset_id: id } })}>Download all</Button>}
        </div>
        {!models.length && <p className="mt-3 text-sm text-muted">No models for this dataset. <Link href="/ml" className="text-navy hover:underline">Train one in ML Studio</Link>.</p>}
      </Card>
      <ErrorBox error={err} />
      {res && (
        <>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            {res.task === "regression" ? <>
              <Stat label="Mean prediction" value={num(res.summary.mean)} />
              <Stat label="Total" value={num(res.summary.total)} />
              <Stat label="Min" value={num(res.summary.min)} />
              <Stat label="Max" value={num(res.summary.max)} />
            </> : <>
              {Object.entries(res.summary.distribution ?? {}).slice(0, 3).map(([k, v]) => <Stat key={k} label={`Predicted ${k}`} value={num(v as number)} />)}
              {res.summary.mean_confidence != null && <Stat label="Mean confidence" value={`${(res.summary.mean_confidence * 100).toFixed(1)}%`} hint={`${res.summary.low_confidence_rows} rows below 60%`} />}
            </>}
          </div>
          <Card title="Predictions" subtitle={res.task === "regression" ? `lower/upper = ${(res.interval_level * 100).toFixed(0)}% prediction interval from holdout residuals` : "confidence = highest class probability"} pad={false}>
            <div className="p-4"><DataTable columns={res.preview.columns} rows={res.preview.rows} maxHeight={480} /></div>
          </Card>
        </>
      )}
    </div>
  );
}

function Single({ id }: { id: number }) {
  const { models } = useModels(id, ["classification", "regression"]);
  const [mid, setMid] = useState<number | null>(null);
  const model = models.find((m) => m.id === mid);
  const schema = useSchema(id);
  const sample = useLoad<any>(() => api(`/api/datasets/${id}/preview?limit=1`), [id]);
  const [row, setRow] = useState<Record<string, string>>({});
  const [res, setRes] = useState<any>(null);
  const [expl, setExpl] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (!mid && models.length) setMid(models[0].id); }, [models, mid]);
  useEffect(() => {
    if (!model || !sample.data) return;
    const first = sample.data.rows[0] ?? [];
    const init: Record<string, string> = {};
    model.features.forEach((f) => { const i = sample.data.columns.indexOf(f); init[f] = i >= 0 && first[i] != null ? String(first[i]) : ""; });
    setRow(init); setRes(null); setExpl(null);
  }, [model, sample.data]);
  const info = (f: string) => schema.data?.columns.find((c) => c.name === f);
  async function run() {
    setBusy(true); setErr(null);
    try {
      const r = await api("/api/predict/batch", { body: { model_id: mid, rows: [row], save: false } });
      setRes(r);
      setExpl(await api("/api/explain/local", { body: { model_id: mid, row, method: "shap" } }));
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  const out = res ? Object.fromEntries(res.preview.columns.map((c: string, i: number) => [c, res.preview.rows[0][i]])) : null;
  return (
    <div className="grid gap-6 xl:grid-cols-[420px_1fr]">
      <Card title="Input values">
        <div className="space-y-3">
          <Field label="Model"><ModelSelect models={models} value={mid} onChange={setMid} /></Field>
          {model?.features.map((f) => {
            const c = info(f);
            const hint = c ? `${c.semantic_type}${c.min !== undefined ? ` · ${num(c.min as number)} – ${num(c.max as number)}`
              : c.sample?.length ? ` · e.g. ${c.sample.map(String).join(", ")}` : ""}` : undefined;
            return (
              <Field key={f} label={f} hint={hint}>
                <Input value={row[f] ?? ""} onChange={(e) => setRow({ ...row, [f]: e.target.value })} />
              </Field>
            );
          })}
          <Button variant="primary" className="w-full" loading={busy} onClick={run} disabled={!mid}>Predict & explain</Button>
          <ErrorBox error={err} />
        </div>
      </Card>
      <div className="space-y-6">
        {out ? (
          <Card title="Prediction">
            <div className="flex flex-wrap items-baseline gap-4">
              <div className="text-3xl font-semibold tabular-nums text-navy">{typeof out.prediction === "number" ? num(out.prediction) : String(out.prediction)}</div>
              {out.lower != null && <div className="text-sm text-muted">{(res.interval_level * 100).toFixed(0)}% interval: {num(out.lower)} – {num(out.upper)}</div>}
              {out.confidence != null && <div className="text-sm text-muted">confidence {(out.confidence * 100).toFixed(1)}%</div>}
            </div>
            {model?.task === "classification" && (
              <div className="mt-3"><KeyValue items={Object.entries(out).filter(([k]) => k.startsWith("p_")).map(([k, v]) => [`P(${k.slice(2)})`, `${((v as number) * 100).toFixed(1)}%`])} /></div>
            )}
          </Card>
        ) : <Card><p className="py-12 text-center text-sm text-muted">Enter values (pre-filled from the first row) and predict.</p></Card>}
        {expl && (
          <Card title="Why this prediction" subtitle="SHAP contributions relative to the average prediction">
            <p className="mb-3 text-sm text-ink-2">{expl.explanation}</p>
            <Plot figure={expl.chart} />
          </Card>
        )}
      </div>
    </div>
  );
}

function Anomaly({ id }: { id: number }) {
  const schema = useSchema(id);
  const [cols, setCols] = useState<string[]>([]);
  const [rate, setRate] = useState("0.02");
  const [res, setRes] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  async function run() {
    setBusy(true); setErr(null);
    try { setRes(await api("/api/predict/anomalies", { body: { dataset_id: id, columns: cols.length ? cols : null, contamination: Number(rate) } })); } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <div className="grid gap-6 xl:grid-cols-[320px_1fr]">
      <Card title="Detection settings">
        <div className="space-y-3">
          <Field label="Variables" hint="Empty = all numeric columns"><MultiSelect options={schema.numericAll} value={cols} onChange={setCols} /></Field>
          <Field label="Expected anomaly rate"><Select value={rate} onChange={(e) => setRate(e.target.value)} options={[{ value: "0.005", label: "0.5%" }, { value: "0.01", label: "1%" }, { value: "0.02", label: "2%" }, { value: "0.05", label: "5%" }, { value: "0.1", label: "10%" }]} /></Field>
          <Button variant="primary" className="w-full" loading={busy} onClick={run}>Detect anomalies</Button>
          <ErrorBox error={err} />
        </div>
      </Card>
      <div className="space-y-6">
        {res ? (
          <>
            <Card title={`${num(res.n_anomalies)} anomalous rows (${(res.rate * 100).toFixed(1)}%)`}><p className="text-sm text-ink-2">{res.summary}</p><div className="mt-3"><Plot figure={res.chart} height={300} /></div></Card>
            <Card title="Most anomalous rows" pad={false}><div className="p-4"><DataTable columns={res.top.columns} rows={res.top.rows} maxHeight={420} /></div></Card>
          </>
        ) : <Card><p className="py-12 text-center text-sm text-muted">Isolation Forest scores every row; each flag lists the variables driving it.</p></Card>}
      </div>
    </div>
  );
}

function UseCases({ go }: { go: (t: Tab) => void }) {
  const cases = [
    { t: "Sales & revenue forecasting", d: "Forecast totals per week/month with prediction intervals.", a: () => go("forecast"), l: "Open forecasting" },
    { t: "Demand forecasting", d: "Forecast units or orders; aggregate by sum per period.", a: () => go("forecast"), l: "Open forecasting" },
    { t: "Customer churn prediction", d: "Train a classifier on a churn label, then score customers and explain drivers.", href: "/ml", l: "Train in ML Studio" },
    { t: "Customer segmentation", d: "Cluster customers on behavioural variables and profile each segment.", href: "/ml", l: "Choose Clustering task" },
    { t: "Customer lifetime value", d: "Regress total spend/value on tenure and behaviour; score with intervals.", href: "/ml", l: "Train a regressor" },
    { t: "Fraud & anomaly detection", d: "Flag unusual transactions and see which variables make them unusual.", a: () => go("anomaly"), l: "Open anomaly detection" },
    { t: "Risk prediction", d: "Classify high-risk cases; audit model fairness in Explainable AI.", href: "/explain", l: "Explainable AI" },
    { t: "Business performance", d: "Combine forecasting with the Insights engine for drivers of change.", href: "/insights", l: "Open Insights" },
  ];
  return (
    <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
      {cases.map((c) => (
        <Card key={c.t} title={c.t}>
          <p className="text-sm text-muted">{c.d}</p>
          <div className="mt-3">{c.href ? <Link href={c.href}><Button size="sm">{c.l}</Button></Link> : <Button size="sm" onClick={c.a}>{c.l}</Button>}</div>
        </Card>
      ))}
    </div>
  );
}
