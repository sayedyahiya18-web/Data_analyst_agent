"use client";

import { Plus, ShieldCheck, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { NeedDataset } from "@/components/NeedDataset";
import {
  Alert, Badge, Button, Card, DataTable, ErrorBox, Field, Input, Modal, PageHeader, Select, Spinner, Stat, severityTone, useToast, cx,
} from "@/components/ui";
import { api } from "@/lib/api";
import { num } from "@/lib/format";
import { useLoad, useSchema } from "@/lib/hooks";
import { useApp } from "@/lib/store";

type Step = { op: string; column?: string; [k: string]: any };

export default function CleaningPage() {
  return (
    <>
      <PageHeader title="Data Cleaning Studio" description="Detect quality issues, review a recommended plan, preview the effect, and approve a new version. The original data is never modified." />
      <NeedDataset>{(id) => <Studio id={id} />}</NeedDataset>
    </>
  );
}

function describe(s: Step): string {
  const extra = Object.entries(s).filter(([k]) => !["op", "column", "reason", "enabled"].includes(k))
    .map(([k, v]) => `${k}=${typeof v === "object" ? JSON.stringify(v) : v}`).join(", ");
  return `${s.op.replace(/_/g, " ")}${s.column ? ` · ${s.column}` : ""}${extra ? ` (${extra})` : ""}`;
}

function Studio({ id }: { id: number }) {
  const { dataset, refreshDatasets, user } = useApp();
  const toast = useToast();
  const assess = useLoad<any>(() => api(`/api/cleaning/${id}/assess`), [id, dataset?.current_version]);
  const schema = useSchema(id);
  const [plan, setPlan] = useState<(Step & { enabled: boolean })[]>([]);
  const [preview, setPreview] = useState<any>(null);
  const [busy, setBusy] = useState<"preview" | "apply" | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [adding, setAdding] = useState(false);
  const [created, setCreated] = useState<any>(null);

  useEffect(() => {
    if (assess.data) setPlan(assess.data.recommended_plan.map((s: Step) => ({ ...s, enabled: true })));
    setPreview(null);
    setCreated(null);
  }, [assess.data]);

  const active = plan.filter((s) => s.enabled)
    .map((s) => Object.fromEntries(Object.entries(s).filter(([k]) => k !== "enabled" && k !== "reason")) as Step);

  async function runPreview() {
    setBusy("preview"); setErr(null);
    try { setPreview(await api(`/api/cleaning/${id}/preview`, { body: { plan: active } })); } catch (e) { setErr(e); } finally { setBusy(null); }
  }
  async function apply() {
    setBusy("apply"); setErr(null);
    try {
      const r = await api(`/api/cleaning/${id}/apply`, { body: { plan: active, approve: false } });
      setCreated(r);
      await refreshDatasets();
      toast(`Version ${r.version.version} created — review and approve it to make it current`, "info");
    } catch (e) { setErr(e); } finally { setBusy(null); }
  }
  async function decide(approve: boolean) {
    const v = created.version.version;
    try {
      if (approve) await api(`/api/datasets/${id}/versions/${v}/approve`, { method: "POST" });
      else await api(`/api/datasets/${id}/versions/${v}`, { method: "DELETE" });
      toast(approve ? `v${v} approved and now current` : `v${v} discarded`);
      setCreated(null);
      await refreshDatasets();
      assess.reload();
    } catch (e) { toast((e as Error).message, "bad"); }
  }

  if (assess.loading && !assess.data) return <Spinner label="Assessing data quality…" />;
  if (assess.error) return <ErrorBox error={assess.error} />;
  const a = assess.data;
  if (!a) return null;
  const counts = a.issues.reduce((m: Record<string, number>, i: any) => ({ ...m, [i.severity]: (m[i.severity] ?? 0) + 1 }), {});

  return (
    <div className="space-y-6">
      {dataset && dataset.pending_versions.length > 0 && !created && (
        <Alert tone="warn" title="Versions awaiting approval">
          Version(s) {dataset.pending_versions.join(", ")} were created but not approved. Review them under Data Workspace → versions.
        </Alert>
      )}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
        <Stat label="Quality score" value={`${a.score}`} hint="out of 100" tone={a.score >= 85 ? "ok" : a.score >= 70 ? "warn" : "bad"} />
        <Stat label="Rows × columns" value={`${num(a.n_rows)} × ${a.n_cols}`} hint={`version ${a.version}`} />
        <Stat label="High severity" value={counts.high ?? 0} tone={counts.high ? "bad" : undefined} />
        <Stat label="Medium severity" value={counts.medium ?? 0} tone={counts.medium ? "warn" : undefined} />
        <Stat label="Low severity" value={counts.low ?? 0} />
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card title="Detected issues" subtitle={`${a.issues.length} found`} pad={false}>
          {a.issues.length === 0 ? <div className="p-5"><Alert tone="ok" title="No issues detected" /></div> : (
            <ul className="max-h-[460px] divide-y divide-line overflow-auto scroll-thin">
              {a.issues.map((i: any, k: number) => (
                <li key={k} className="flex gap-3 px-5 py-2.5">
                  <Badge tone={severityTone(i.severity)}>{i.severity}</Badge>
                  <div className="min-w-0 text-sm">
                    <span className="font-medium text-ink">{i.column ?? "Dataset"}</span>
                    <span className="ml-1.5 text-xs text-muted">{i.type.replace(/_/g, " ")}</span>
                    <div className="text-ink-2">{i.message}</div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card title="Cleaning plan" subtitle="Toggle, remove or add operations, then preview"
          actions={<Button size="sm" icon={<Plus className="h-3.5 w-3.5" />} onClick={() => setAdding(true)}>Add step</Button>} pad={false}>
          {plan.length === 0 ? <p className="p-5 text-sm text-muted">No operations. Add a step to transform the data.</p> : (
            <ul className="max-h-[400px] divide-y divide-line overflow-auto scroll-thin">
              {plan.map((s, k) => (
                <li key={k} className="flex items-start gap-3 px-5 py-2.5">
                  <input type="checkbox" className="mt-1 accent-[#1e3a5f]" checked={s.enabled}
                    onChange={() => setPlan(plan.map((p, j) => (j === k ? { ...p, enabled: !p.enabled } : p)))} />
                  <div className={cx("min-w-0 flex-1 text-sm", !s.enabled && "opacity-50")}>
                    <div className="text-ink">{describe(s)}</div>
                    {s.reason && <div className="text-xs text-muted">{s.reason}</div>}
                  </div>
                  <button className="text-faint hover:text-bad" onClick={() => setPlan(plan.filter((_, j) => j !== k))}><Trash2 className="h-4 w-4" /></button>
                </li>
              ))}
            </ul>
          )}
          <div className="flex justify-end gap-2 border-t border-line px-5 py-3">
            <Button loading={busy === "preview"} onClick={runPreview} disabled={!active.length}>Preview changes</Button>
            {user?.role !== "viewer" && dataset?.is_owner !== false && (
              <Button variant="primary" loading={busy === "apply"} onClick={apply} disabled={!preview || !active.length}>Create new version</Button>
            )}
          </div>
        </Card>
      </div>
      <ErrorBox error={err} />

      {created && (
        <Card title={`Version ${created.version.version} created — approval required`} className="border-warn/40">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <p className="text-sm text-ink-2">
              The cleaned data has been saved as <b>v{created.version.version}</b> ({num(created.version.n_rows)} rows). The current
              version is unchanged until you approve. Quality score {created.comparison.score_before} → <b>{created.comparison.score_after}</b>.
            </p>
            <div className="flex gap-2">
              <Button variant="danger" onClick={() => decide(false)}>Discard</Button>
              <Button variant="primary" icon={<ShieldCheck className="h-4 w-4" />} onClick={() => decide(true)}>Approve & make current</Button>
            </div>
          </div>
        </Card>
      )}

      {preview && (
        <Card title="Before / after" subtitle="Preview only — nothing has been saved yet">
          <div className="mb-4 grid grid-cols-2 gap-4 md:grid-cols-4">
            <Compare label="Quality score" a={preview.comparison.score_before} b={preview.comparison.score_after} higherBetter />
            <Compare label="Rows" a={preview.comparison.rows_before} b={preview.comparison.rows_after} />
            <Compare label="Columns" a={preview.comparison.cols_before} b={preview.comparison.cols_after} />
            <Compare label="Missing cells" a={preview.comparison.missing_before} b={preview.comparison.missing_after} higherBetter={false} />
          </div>
          <div className="mb-4">
            <div className="mb-1.5 text-xs font-semibold text-ink-2">Operation log</div>
            <ul className="space-y-1 text-sm">
              {preview.log.map((l: any, i: number) => (
                <li key={i} className="flex gap-2">
                  <Badge tone={l.status === "applied" ? "ok" : "warn"}>{l.status}</Badge>
                  <span className="text-ink-2">{describe(l)} — {l.detail}</span>
                </li>
              ))}
            </ul>
          </div>
          <DataTable columns={preview.preview.columns} rows={preview.preview.rows} maxHeight={320} />
        </Card>
      )}

      {adding && <AddStep columns={schema.columns} onClose={() => setAdding(false)} onAdd={(s) => { setPlan([...plan, { ...s, enabled: true }]); setAdding(false); setPreview(null); }} />}
    </div>
  );
}

function Compare({ label, a, b, higherBetter }: { label: string; a: number; b: number; higherBetter?: boolean }) {
  const better = higherBetter === undefined ? null : higherBetter ? b > a : b < a;
  return (
    <div className="rounded-lg border border-line p-3">
      <div className="text-xs text-muted">{label}</div>
      <div className="mt-1 text-lg font-semibold tabular-nums">
        {num(a)} <span className="text-faint">→</span> <span className={cx(better === true && "text-ok", better === false && b !== a && "text-bad")}>{num(b)}</span>
      </div>
    </div>
  );
}

const OPS: Record<string, { label: string; fields: { key: string; label: string; options?: string[]; type?: string }[]; noColumn?: boolean }> = {
  drop_duplicates: { label: "Remove duplicate rows", fields: [], noColumn: true },
  impute: { label: "Fill missing values", fields: [{ key: "strategy", label: "Strategy", options: ["median", "mean", "mode", "constant", "ffill", "bfill", "interpolate", "drop_rows"] }, { key: "value", label: "Constant value (if constant)" }] },
  drop_column: { label: "Drop column", fields: [] },
  convert_type: { label: "Convert type", fields: [{ key: "to", label: "To", options: ["numeric", "integer", "datetime", "string", "category"] }] },
  trim_whitespace: { label: "Trim whitespace", fields: [] },
  standardize_case: { label: "Standardize text case", fields: [{ key: "case", label: "Case", options: ["title", "lower", "upper"] }] },
  handle_outliers: { label: "Handle outliers", fields: [{ key: "method", label: "Method", options: ["iqr", "zscore"] }, { key: "action", label: "Action", options: ["clip", "remove", "flag"] }, { key: "k", label: "IQR multiplier", type: "number" }] },
  normalize: { label: "Normalize / transform", fields: [{ key: "method", label: "Method", options: ["zscore", "minmax", "log"] }, { key: "new_column", label: "New column name (optional)" }] },
  encode: { label: "Encode categorical", fields: [{ key: "method", label: "Method", options: ["onehot", "label"] }] },
  datetime_parts: { label: "Extract date parts", fields: [] },
  bin: { label: "Quantile binning", fields: [{ key: "bins", label: "Bins", type: "number" }] },
  invalid_to_null: { label: "Invalid values → null", fields: [{ key: "rule", label: "Rule", options: ["negative", "range"] }, { key: "min", label: "Min (range)", type: "number" }, { key: "max", label: "Max (range)", type: "number" }] },
  ratio: { label: "Ratio feature", fields: [{ key: "numerator", label: "Numerator column" }, { key: "denominator", label: "Denominator column" }, { key: "new_column", label: "New column name" }], noColumn: true },
  filter_rows: { label: "Filter rows", fields: [{ key: "expression", label: "Keep rows where (pandas query), e.g. units > 0" }], noColumn: true },
  rename: { label: "Rename column", fields: [{ key: "new_name", label: "New name" }] },
};

function AddStep({ columns, onClose, onAdd }: { columns: string[]; onClose: () => void; onAdd: (s: Step) => void }) {
  const [op, setOp] = useState("impute");
  const [column, setColumn] = useState("");
  const [vals, setVals] = useState<Record<string, string>>({});
  const spec = OPS[op];
  function add() {
    const s: Step = { op };
    if (!spec.noColumn) s.column = column;
    for (const f of spec.fields) {
      const v = vals[f.key] ?? f.options?.[0];
      if (v !== undefined && v !== "") s[f.key] = f.type === "number" ? Number(v) : v;
    }
    onAdd(s);
  }
  return (
    <Modal open title="Add cleaning step" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" onClick={add} disabled={!spec.noColumn && !column}>Add</Button></>}>
      <div className="space-y-3">
        <Field label="Operation"><Select value={op} onChange={(e) => { setOp(e.target.value); setVals({}); }} options={Object.entries(OPS).map(([k, v]) => ({ value: k, label: v.label }))} /></Field>
        {!spec.noColumn && <Field label="Column"><Select value={column} onChange={(e) => setColumn(e.target.value)} placeholder="Choose column" options={columns} /></Field>}
        {spec.fields.map((f) => (
          <Field key={f.key} label={f.label}>
            {f.options ? <Select value={vals[f.key] ?? f.options[0]} onChange={(e) => setVals({ ...vals, [f.key]: e.target.value })} options={f.options} />
              : <Input type={f.type ?? "text"} value={vals[f.key] ?? ""} onChange={(e) => setVals({ ...vals, [f.key]: e.target.value })} />}
          </Field>
        ))}
      </div>
    </Modal>
  );
}
