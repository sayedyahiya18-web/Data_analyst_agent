"use client";

import { FlaskRound, Plus, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { ModelSelect, useModels } from "@/components/ModelPicker";
import { NeedDataset } from "@/components/NeedDataset";
import { Plot } from "@/components/Plot";
import { Alert, Badge, Button, Card, DataTable, ErrorBox, Field, Input, PageHeader, Select, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { num } from "@/lib/format";
import { useSchema } from "@/lib/hooks";

export default function WhatIfPage() {
  return (
    <>
      <PageHeader title="What-If Simulator" description="Change model inputs and compare simulated outcomes against the baseline. Simulations use a trained model and are always labelled as simulated, never as observed results." />
      <NeedDataset>{(id) => <WhatIf id={id} />}</NeedDataset>
    </>
  );
}

type Change = { feature: string; op: string; value: string; where_column?: string; where_value?: string };
type Scenario = { name: string; changes: Change[] };

function WhatIf({ id }: { id: number }) {
  const { models, loading } = useModels(id, ["classification", "regression"]);
  const schema = useSchema(id);
  const [mid, setMid] = useState<number | null>(null);
  const model = models.find((m) => m.id === mid);
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [r, setR] = useState<any>(null);
  const [sens, setSens] = useState<any>(null);
  const [sensFeature, setSensFeature] = useState("");
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState<"sim" | "sens" | null>(null);

  useEffect(() => { setMid(models[0]?.id ?? null); }, [models.length, id]); // eslint-disable-line react-hooks/exhaustive-deps
  const numericFeatures = model ? model.features.filter((f) => schema.numeric.includes(f)) : [];
  useEffect(() => {
    if (!model) return;
    const f = numericFeatures[0] ?? model.features[0];
    setScenarios([
      { name: `${f} +20%`, changes: [{ feature: f, op: "pct", value: "20" }] },
      { name: `${f} −10%`, changes: [{ feature: f, op: "pct", value: "-10" }] },
    ]);
    setSensFeature(numericFeatures[0] ?? "");
    setR(null); setSens(null);
  }, [mid, schema.data]); // eslint-disable-line react-hooks/exhaustive-deps

  async function simulate() {
    setBusy("sim"); setErr(null);
    try {
      setR(await api("/api/whatif/simulate", { body: { model_id: mid, scenarios: scenarios.map((s) => ({
        name: s.name, changes: s.changes.map((c) => ({ feature: c.feature, op: c.op, value: c.op === "set" && isNaN(Number(c.value)) ? c.value : Number(c.value),
          ...(c.where_column ? { where_column: c.where_column, where_value: c.where_value } : {}) })) })) } }));
    } catch (e) { setErr(e); } finally { setBusy(null); }
  }
  async function sensitivity() {
    setBusy("sens"); setErr(null);
    try { setSens(await api("/api/whatif/sensitivity", { body: { model_id: mid, feature: sensFeature } })); } catch (e) { setErr(e); } finally { setBusy(null); }
  }
  const upd = (si: number, ci: number, patch: Partial<Change>) =>
    setScenarios(scenarios.map((s, i) => (i !== si ? s : { ...s, changes: s.changes.map((c, j) => (j === ci ? { ...c, ...patch } : c)) })));

  if (loading && !models.length) return <Spinner />;
  if (!models.length) return <Alert tone="info" title="No models available">Train a classification or regression model in ML Studio; simulations run through it.</Alert>;
  return (
    <div className="space-y-6">
      <div className="max-w-xl"><Field label="Model"><ModelSelect models={models} value={mid} onChange={setMid} /></Field></div>
      <Card title="Scenarios" subtitle="Each scenario modifies one or more inputs for all rows (or a filtered subset)"
        actions={<Button size="sm" icon={<Plus className="h-3.5 w-3.5" />} onClick={() => model && setScenarios([...scenarios, { name: `Scenario ${scenarios.length + 1}`, changes: [{ feature: model.features[0], op: "pct", value: "10" }] }])}>Add scenario</Button>}>
        <div className="space-y-4">
          {scenarios.map((s, si) => (
            <div key={si} className="rounded-lg border border-line p-3">
              <div className="mb-2 flex items-center gap-2">
                <Input value={s.name} onChange={(e) => setScenarios(scenarios.map((x, i) => (i === si ? { ...x, name: e.target.value } : x)))} className="max-w-xs font-medium" />
                <Button size="sm" variant="ghost" onClick={() => setScenarios(scenarios.map((x, i) => (i === si ? { ...x, changes: [...x.changes, { feature: model!.features[0], op: "pct", value: "0" }] } : x)))}>+ change</Button>
                <button className="ml-auto text-faint hover:text-bad" onClick={() => setScenarios(scenarios.filter((_, i) => i !== si))}><Trash2 className="h-4 w-4" /></button>
              </div>
              {s.changes.map((c, ci) => (
                <div key={ci} className="mb-2 grid gap-2 md:grid-cols-[1.4fr_1fr_0.8fr_1.2fr_1fr]">
                  <Select value={c.feature} onChange={(e) => upd(si, ci, { feature: e.target.value })} options={model?.features ?? []} />
                  <Select value={c.op} onChange={(e) => upd(si, ci, { op: e.target.value })} options={[{ value: "pct", label: "change by %" }, { value: "add", label: "add" }, { value: "multiply", label: "multiply by" }, { value: "set", label: "set to" }]} />
                  <Input value={c.value} onChange={(e) => upd(si, ci, { value: e.target.value })} />
                  <Select value={c.where_column ?? ""} onChange={(e) => upd(si, ci, { where_column: e.target.value || undefined })} placeholder="for all rows" options={schema.categorical} />
                  {c.where_column ? <Input placeholder="where value =" value={c.where_value ?? ""} onChange={(e) => upd(si, ci, { where_value: e.target.value })} /> : <div />}
                </div>
              ))}
            </div>
          ))}
          <Button variant="primary" loading={busy === "sim"} onClick={simulate} disabled={!scenarios.length} icon={<FlaskRound className="h-4 w-4" />}>Run simulation</Button>
        </div>
      </Card>
      <ErrorBox error={err} />
      {r && (
        <Card title="Simulated outcomes" actions={<Badge tone="warn">SIMULATED</Badge>}>
          <p className="text-sm text-ink-2">{r.summary}</p>
          <div className="mt-3 grid gap-6 lg:grid-cols-2">
            <Plot figure={r.chart} height={300} />
            <div>
              <DataTable columns={["Scenario", r.baseline.metric, "Δ vs baseline", "Δ %", "Rows affected"]}
                rows={[["Baseline (observed inputs)", r.baseline.value, null, null, null],
                  ...r.scenarios.map((s: any) => [s.name, s.value, s.delta, s.pct_delta != null ? `${(s.pct_delta * 100).toFixed(2)}%` : "—", s.rows_affected])]} />
              {r.scenarios.flatMap((s: any) => s.warnings).map((w: string, i: number) => <div key={i} className="mt-2"><Alert tone="warn">{w}</Alert></div>)}
            </div>
          </div>
          <div className="mt-4">
            <div className="mb-1 text-xs font-semibold text-ink-2">Assumptions & limitations</div>
            <ul className="list-inside list-disc space-y-0.5 text-xs text-muted">{r.assumptions.map((a: string) => <li key={a}>{a}</li>)}</ul>
          </div>
        </Card>
      )}
      <Card title="Sensitivity analysis" subtitle="How the model output responds as one input varies from −30% to +30%">
        <div className="flex flex-wrap items-end gap-3">
          <Field label="Numeric feature" className="min-w-[240px]"><Select value={sensFeature} onChange={(e) => setSensFeature(e.target.value)} options={numericFeatures} /></Field>
          <Button loading={busy === "sens"} onClick={sensitivity} disabled={!sensFeature}>Run sensitivity</Button>
        </div>
        {sens && <><p className="mt-3 text-sm text-ink-2">{sens.summary}</p><Plot figure={sens.chart} height={300} /></>}
        {sens && <p className="text-xs text-muted">Range of {sens.metric.toLowerCase()}: {num(Math.min(...sens.values))} – {num(Math.max(...sens.values))}</p>}
      </Card>
    </div>
  );
}
