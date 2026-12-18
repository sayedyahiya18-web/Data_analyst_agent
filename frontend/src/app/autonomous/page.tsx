"use client";

import { ArrowRight, CheckCircle2, CircleDashed, Loader2, MinusCircle, Sparkles, XCircle } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { NeedDataset } from "@/components/NeedDataset";
import { Alert, Badge, Button, Card, DataTable, ErrorBox, Field, PageHeader, Progress, Select, Textarea, cx } from "@/components/ui";
import { api } from "@/lib/api";
import { useJob, useLoad, useSchema } from "@/lib/hooks";
import { useApp } from "@/lib/store";

export default function AutonomousPage() {
  return (
    <>
      <PageHeader title="Autonomous Analyst" description="Describe your objective. A team of specialised agents plans the workflow, executes it with real analytical libraries, validates every output and writes the report." />
      <NeedDataset>{(id) => <Autonomous id={id} />}</NeedDataset>
    </>
  );
}

const EXAMPLES = [
  "Give me a complete analysis of this dataset",
  "Predict which customers will churn and explain why",
  "Forecast revenue for the next quarter",
  "Why did revenue decrease recently?",
  "Segment customers into groups",
];

function Autonomous({ id }: { id: number }) {
  const { refreshDatasets, user } = useApp();
  const schema = useSchema(id);
  const agents = useLoad<{ name: string; role: string }[]>(() => api("/api/agents"), []);
  const [objective, setObjective] = useState(EXAMPLES[0]);
  const [target, setTarget] = useState("");
  const [tune, setTune] = useState(false);
  const [plan, setPlan] = useState<any>(null);
  const [planErr, setPlanErr] = useState<unknown>(null);
  const [result, setResult] = useState<any>(null);
  const job = useJob();

  useEffect(() => {
    const t = setTimeout(() => {
      api("/api/agents/plan", { body: { dataset_id: id, objective, target: target || null } }).then(setPlan).catch(setPlanErr);
    }, 350);
    return () => clearTimeout(t);
  }, [id, objective, target]);

  async function run() {
    setResult(null);
    const done = await job.start(() => api("/api/agents/run", { body: { dataset_id: id, objective, target: target || null, tune } }));
    if (done) { setResult(done.result); refreshDatasets(); }
  }

  const current = job.running ? (job.job?.message ?? "").split(":")[0].replace(" agent", "") : null;
  const steps: { agent: string; depends_on: string[] }[] = plan?.steps ?? [];
  const traceBy = Object.fromEntries((result?.trace ?? []).map((t: any) => [t.agent, t]));
  const roleOf = (n: string) => agents.data?.find((a) => a.name === n)?.role;

  return (
    <div className="grid gap-6 xl:grid-cols-[420px_1fr]">
      <div className="space-y-6">
        <Card title="Objective">
          <div className="space-y-3">
            <Textarea rows={3} value={objective} onChange={(e) => setObjective(e.target.value)} />
            <div className="flex flex-wrap gap-1.5">
              {EXAMPLES.map((e) => <button key={e} onClick={() => setObjective(e)} className="rounded-full border border-line px-2.5 py-1 text-xs text-ink-2 hover:border-navy/40 hover:bg-navy-50">{e}</button>)}
            </div>
            <Field label="Prediction target" hint={plan?.target ? `Inferred from objective: ${plan.target}` : "Optional — inferred from the objective or the data"}>
              <Select value={target} onChange={(e) => setTarget(e.target.value)} placeholder="Auto" options={schema.columns} />
            </Field>
            <label className="flex items-center gap-2 text-sm text-ink-2"><input type="checkbox" className="accent-[#1e3a5f]" checked={tune} onChange={(e) => setTune(e.target.checked)} />Tune hyperparameters (slower, usually more accurate)</label>
            <Button variant="primary" className="w-full" icon={<Sparkles className="h-4 w-4" />} loading={job.running} onClick={run} disabled={!objective.trim() || user?.role === "viewer"}>Run autonomous analysis</Button>
            {user?.role === "viewer" && <p className="text-xs text-muted">Viewers cannot launch autonomous runs.</p>}
            {job.running && <Progress value={job.job?.progress ?? 0.02} label={job.job?.message || "Queued"} />}
            <ErrorBox error={job.error || planErr} />
          </div>
        </Card>
        <Alert tone="info" title="Safeguards">Agents never claim operations they did not execute. Cleaning works on a copy and saves a version that awaits your approval. The Validation agent recomputes key figures and checks model and test assumptions.</Alert>
      </div>

      <div className="space-y-6">
        <Card title="Execution plan" subtitle={plan ? `Objective type: ${plan.objective_kind.replace("_", " ")}${plan.metric ? ` · primary metric: ${plan.metric}` : ""}` : "Planning…"}>
          <ol className="relative space-y-1">
            {steps.map((s, i) => {
              const t = traceBy[s.agent];
              const running = job.running && current === s.agent;
              const status = t?.status ?? (running ? "running" : "pending");
              return (
                <li key={s.agent} className={cx("flex gap-3 rounded-lg px-3 py-2.5", running && "bg-teal-50", t && "border border-line")}>
                  <div className="mt-0.5">
                    {status === "succeeded" ? <CheckCircle2 className="h-5 w-5 text-ok" /> : status === "failed" ? <XCircle className="h-5 w-5 text-bad" />
                      : status === "skipped" ? <MinusCircle className="h-5 w-5 text-faint" /> : running ? <Loader2 className="h-5 w-5 animate-spin text-teal" /> : <CircleDashed className="h-5 w-5 text-line-strong" />}
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold">{i + 1}. {s.agent} Agent</span>
                      <span className="text-xs text-muted">{roleOf(s.agent)}</span>
                      {t && <span className="ml-auto text-xs text-faint">{t.seconds}s</span>}
                    </div>
                    {s.depends_on.length > 0 && !t && <div className="text-[11px] text-faint">after {s.depends_on.join(", ")}</div>}
                    {t && <p className="mt-1 text-sm leading-relaxed text-ink-2">{t.summary}</p>}
                  </div>
                </li>
              );
            })}
          </ol>
        </Card>

        {result && (
          <>
            <Card title="Outputs">
              <div className="flex flex-wrap gap-2">
                {result.report_id && <Link href="/reports"><Button variant="primary" icon={<ArrowRight className="h-4 w-4" />}>Open report #{result.report_id}</Button></Link>}
                {result.model_id && <Link href="/ml"><Button>View model #{result.model_id}</Button></Link>}
                <Link href="/eda"><Button>EDA results</Button></Link>
                <Link href="/insights"><Button>Insights</Button></Link>
              </div>
              {result.pending_version && (
                <div className="mt-3"><Alert tone="warn" title={`Cleaned data saved as version ${result.pending_version} — awaiting your approval`}>
                  Review it in the Cleaning Studio or Data Workspace → versions. The original remains the current version until you approve.
                </Alert></div>
              )}
            </Card>
            <Card title="Validation agent checks" subtitle={`${result.validation.filter((c: any) => c.passed).length} of ${result.validation.length} passed`}>
              <DataTable numberAlign={false} columns={["Check", "Result", "Detail"]}
                rows={result.validation.map((c: any) => [c.check, c.passed ? "✓ passed" : c.severity === "warning" ? "⚠ warning" : "✗ failed", c.detail])} />
              <div className="mt-2 flex gap-2">
                <Badge tone="ok">{result.validation.filter((c: any) => c.passed).length} passed</Badge>
                <Badge tone="warn">{result.validation.filter((c: any) => !c.passed && c.severity === "warning").length} warnings</Badge>
                <Badge tone="bad">{result.validation.filter((c: any) => !c.passed && c.severity === "error").length} errors</Badge>
              </div>
            </Card>
          </>
        )}
      </div>
    </div>
  );
}
