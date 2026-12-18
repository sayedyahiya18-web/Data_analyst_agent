"use client";

import { Archive, BrainCircuit, Download, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { useModels } from "@/components/ModelPicker";
import { NeedDataset } from "@/components/NeedDataset";
import { ChartCard } from "@/components/Plot";
import {
  Alert, Badge, Button, Card, DataTable, Empty, ErrorBox, Field, Input, MultiSelect, PageHeader, Progress, Select, Spinner, Stat, cx, useToast,
} from "@/components/ui";
import { api, download } from "@/lib/api";
import { num, when } from "@/lib/format";
import { useJob, useLoad, useSchema } from "@/lib/hooks";
import { useApp } from "@/lib/store";

export default function MLPage() {
  return (
    <>
      <PageHeader title="Machine Learning Studio" description="AutoML: task detection, leakage-safe preprocessing, cross-validated model comparison, hyperparameter tuning, holdout evaluation and model documentation." />
      <NeedDataset>{(id) => <Studio id={id} />}</NeedDataset>
    </>
  );
}

function Studio({ id }: { id: number }) {
  const models = useModels(id);
  const [selected, setSelected] = useState<number | null>(null);
  useEffect(() => { setSelected(null); }, [id]);
  useEffect(() => { if (selected === null && models.models.length) setSelected(models.models[0].id); }, [models.models, selected]);
  return (
    <div className="grid gap-6 xl:grid-cols-[360px_1fr]">
      <div className="space-y-6">
        <TrainPanel id={id} onTrained={(mid) => { models.reload(); setSelected(mid); }} />
        <Card title="Trained models" subtitle="For this dataset" pad={false}>
          {models.loading && !models.data ? <div className="px-5"><Spinner /></div> : models.models.length === 0 ? (
            <p className="p-5 text-sm text-muted">No models yet.</p>
          ) : (
            <ul className="divide-y divide-line">
              {models.models.map((m) => (
                <li key={m.id}>
                  <button onClick={() => setSelected(m.id)} className={cx("w-full px-5 py-2.5 text-left hover:bg-canvas", selected === m.id && "bg-navy-50/60")}>
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-sm font-medium">#{m.id} {m.name}</span>
                      {m.status === "archived" ? <Badge>archived</Badge> : <Badge tone="navy">{m.task}</Badge>}
                    </div>
                    <div className="text-xs text-muted">{m.algorithm} · v{m.version} · {when(m.created_at)}</div>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      <div>{selected ? <ModelDetail mid={selected} onChanged={() => models.reload()} onDeleted={() => { setSelected(null); models.reload(); }} /> :
        <Empty icon={<BrainCircuit className="h-8 w-8" />} title="Train your first model">Configure a task on the left. AutoML compares several algorithms and documents the best one.</Empty>}</div>
    </div>
  );
}

function TrainPanel({ id, onTrained }: { id: number; onTrained: (mid: number) => void }) {
  const { user } = useApp();
  const schema = useSchema(id);
  const sug = useLoad<any>(() => api(`/api/ml/${id}/suggest`), [id]);
  const [task, setTask] = useState("auto");
  const [target, setTarget] = useState("");
  const [features, setFeatures] = useState<string[]>([]);
  const [algos, setAlgos] = useState<string[]>([]);
  const [tune, setTune] = useState(true);
  const [testSize, setTestSize] = useState("0.2");
  const [k, setK] = useState("");
  const job = useJob();
  const toast = useToast();

  useEffect(() => {
    if (sug.data) {
      setTarget(sug.data.suggested ?? "");
      setFeatures(sug.data.features ?? []);
      setTask("auto");
      setAlgos([]);
    }
  }, [sug.data]);

  const clustering = task === "clustering";
  const algoOptions: string[] = sug.data?.algorithms?.[task === "regression" ? "regression" : "classification"] ?? [];

  async function train() {
    const done = await job.start(() => api("/api/ml/train", { body: {
      dataset_id: id, target: clustering ? null : target || null, task: task === "auto" ? null : task,
      features: features.length ? features : null, algorithms: algos.length ? algos : null, tune,
      test_size: Number(testSize), n_clusters: k ? Number(k) : null } }));
    if (done) { toast(`Model #${done.result.model_id} trained: ${done.result.algorithm}`); onTrained(done.result.model_id); }
  }
  if (user?.role === "viewer") return <Alert tone="info">Viewers can inspect models but not train them.</Alert>;
  return (
    <Card title="Train a model">
      <div className="space-y-3">
        <Field label="Task"><Select value={task} onChange={(e) => setTask(e.target.value)} options={[
          { value: "auto", label: "Auto-detect from target" }, { value: "classification", label: "Classification" },
          { value: "regression", label: "Regression" }, { value: "clustering", label: "Clustering (segmentation)" }]} /></Field>
        {!clustering && (
          <Field label="Target" hint={sug.data?.suggested ? `Suggested: ${sug.data.suggested} (${sug.data.task})` : "No obvious target detected"}>
            <Select value={target} onChange={(e) => setTarget(e.target.value)} placeholder="Choose target" options={schema.columns} />
          </Field>
        )}
        <Field label="Features" hint="Leave empty to let AutoML select (identifiers, free text and leaky columns are excluded)">
          <MultiSelect options={schema.columns.filter((c) => c !== target)} value={features} onChange={setFeatures} />
        </Field>
        {!clustering && algoOptions.length > 0 && (
          <Field label="Algorithms" hint="Empty = all candidates"><MultiSelect options={algoOptions} value={algos} onChange={setAlgos} /></Field>
        )}
        <div className="grid grid-cols-2 gap-3">
          {!clustering ? <Field label="Test size"><Select value={testSize} onChange={(e) => setTestSize(e.target.value)} options={["0.15", "0.2", "0.25", "0.3"]} /></Field>
            : <Field label="Clusters (k)" hint="Empty = choose by silhouette"><Input type="number" min={2} max={15} value={k} onChange={(e) => setK(e.target.value)} /></Field>}
          {!clustering && (
            <label className="mt-6 flex items-center gap-2 text-sm text-ink-2"><input type="checkbox" className="accent-[#1e3a5f]" checked={tune} onChange={(e) => setTune(e.target.checked)} />Tune hyperparameters</label>
          )}
        </div>
        {sug.data?.excluded?.length > 0 && !features.length && (
          <div className="text-xs text-muted">Auto-excluded: {sug.data.excluded.map((e: any) => `${e.column} (${e.reason})`).join("; ")}</div>
        )}
        <Button variant="primary" className="w-full" loading={job.running} onClick={train} disabled={!clustering && !target && task !== "auto"}>Start training</Button>
        {job.running && <Progress value={job.job?.progress ?? 0.02} label={job.job?.message || "Queued"} />}
        <ErrorBox error={job.error} />
      </div>
    </Card>
  );
}

function ModelDetail({ mid, onChanged, onDeleted }: { mid: number; onChanged: () => void; onDeleted: () => void }) {
  const { data: m, error, loading, reload } = useLoad<any>(() => api(`/api/ml/models/${mid}`), [mid]);
  const toast = useToast();
  if (loading && !m) return <Spinner />;
  if (error) return <ErrorBox error={error} />;
  if (!m) return null;
  const d = m.details;
  const met = m.metrics;
  async function archive() {
    await api(`/api/ml/models/${mid}`, { method: "PATCH", body: { status: m.status === "archived" ? "active" : "archived" } });
    reload(); onChanged();
  }
  async function del() {
    if (!window.confirm(`Delete model #${mid} permanently?`)) return;
    try { await api(`/api/ml/models/${mid}?confirm=true`, { method: "DELETE" }); toast("Model deleted"); onDeleted(); } catch (e) { toast((e as Error).message, "bad"); }
  }
  const stats: [string, string, ("ok" | "warn" | "bad")?][] = m.task === "classification"
    ? [["Accuracy", num(met.accuracy, 3)], ["Precision", num(met.precision, 3)], ["Recall", num(met.recall, 3)], ["F1", num(met.f1, 3)], ["ROC-AUC", num(met.roc_auc, 3)], ["Baseline acc.", num(met.baseline_accuracy, 3)]]
    : m.task === "regression"
      ? [["R²", num(met.r2, 3)], ["RMSE", num(met.rmse)], ["MAE", num(met.mae)], ["MSE", num(met.mse)], ["MAPE", met.mape != null ? `${(met.mape * 100).toFixed(1)}%` : "—"], ["Baseline RMSE", num(met.baseline_rmse)]]
      : [["Silhouette", num(met.silhouette, 3)], ["Davies–Bouldin", num(met.davies_bouldin, 3)], ["Clusters", String(met.k)], ["2-D variance", `${(met.explained_variance_2d * 100).toFixed(0)}%`]];
  return (
    <div className="space-y-6">
      <Card title={`#${m.id} ${m.name}`} subtitle={`${m.algorithm} · ${m.task}${m.target ? ` of ${m.target}` : ""} · dataset v${m.dataset_version} · trained ${when(m.created_at)}`}
        actions={<>
          {m.task !== "clustering" && <Button size="sm" icon={<Download className="h-3.5 w-3.5" />} onClick={() => download("/api/predict/batch/download", `predictions_model${mid}.csv`, { method: "POST", body: { model_id: mid, dataset_id: m.dataset_id } })}>Predictions CSV</Button>}
          <Button size="sm" icon={<Archive className="h-3.5 w-3.5" />} onClick={archive}>{m.status === "archived" ? "Restore" : "Archive"}</Button>
          <Button size="sm" variant="danger" icon={<Trash2 className="h-3.5 w-3.5" />} onClick={del}>Delete</Button>
        </>}>
        <p className="text-sm leading-relaxed text-ink-2">{d.documentation}</p>
        <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
          {stats.map(([l, v]) => <Stat key={l} label={l} value={v} />)}
        </div>
        <div className="mt-4 grid gap-2 text-xs text-muted md:grid-cols-2">
          <div><span className="font-medium text-ink-2">Validation:</span> {d.validation}</div>
          {d.n_train && <div><span className="font-medium text-ink-2">Data:</span> {num(d.n_train)} train / {num(d.n_test)} test rows · {d.train_seconds}s</div>}
          {d.best_params && Object.keys(d.best_params).length > 0 && <div className="md:col-span-2"><span className="font-medium text-ink-2">Tuned parameters:</span> {Object.entries(d.best_params).map(([k, v]) => `${k.replace("model__", "")}=${v}`).join(", ")}</div>}
          <div className="md:col-span-2"><span className="font-medium text-ink-2">Features ({m.features.length}):</span> {m.features.join(", ")}</div>
          {d.excluded_features?.length > 0 && <div className="md:col-span-2"><span className="font-medium text-ink-2">Excluded:</span> {d.excluded_features.map((e: any) => `${e.column} (${e.reason})`).join("; ")}</div>}
        </div>
        {m.task === "classification" && met.roc_auc > 0.995 && <div className="mt-3"><Alert tone="warn" title="Suspiciously high performance">Check for target leakage — a feature may encode the outcome.</Alert></div>}
        {m.task === "regression" && met.r2 > 0.995 && <div className="mt-3"><Alert tone="warn" title="Near-perfect fit">R² this high often means a feature is derived from the target (leakage).</Alert></div>}
      </Card>
      <Card title="Model comparison" pad={false}>
        <div className="p-4">
          <DataTable columns={m.task === "clustering" ? ["Algorithm", "k / clusters", "Silhouette", "Davies–Bouldin", "Noise"] : ["Algorithm", "CV score", "± std", "Tuned CV", "Holdout", "Fit (s)", "Note"]}
            rows={m.task === "clustering"
              ? m.leaderboard.map((r: any) => [r.algorithm, r.k ?? r.clusters, r.silhouette, r.davies_bouldin, r.noise_fraction ?? null])
              : m.leaderboard.map((r: any) => [r.algorithm + (r.algorithm === m.algorithm ? " ★" : ""), r.cv_score, r.cv_std, r.tuned_cv_score ?? null, r.test_score ?? null, r.fit_seconds ?? null, r.error ?? ""])} />
          {m.task !== "clustering" && <p className="mt-2 text-xs text-muted">Scores use {d.scoring}{d.scoring?.startsWith("neg") ? " (higher, i.e. closer to zero, is better)" : ""}. ★ = selected model.</p>}
        </div>
      </Card>
      {d.cluster_descriptions && (
        <Card title="Segments">
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {d.cluster_descriptions.map((c: any) => (
              <div key={c.cluster} className="rounded-lg border border-line p-3">
                <div className="flex justify-between text-sm font-medium"><span>Cluster {c.cluster}</span><span className="text-muted">{(c.share * 100).toFixed(1)}%</span></div>
                <div className="mt-1 text-xs text-ink-2">{c.traits.length ? c.traits.join(", ") : "Close to the overall average"}</div>
              </div>
            ))}
          </div>
          {d.cluster_profiles && <div className="mt-4"><DataTable columns={["cluster", ...d.cluster_profiles.columns]} rows={d.cluster_profiles.rows} /></div>}
        </Card>
      )}
      <div className="grid gap-4 lg:grid-cols-2">
        {(d.charts ?? []).map((c: any) => <ChartCard key={c.id} title={c.title} figure={c.figure} />)}
      </div>
    </div>
  );
}
