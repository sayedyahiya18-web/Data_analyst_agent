"use client";

import { CheckCircle2, CircleHelp, Wand2, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { NeedDataset } from "@/components/NeedDataset";
import { Plot } from "@/components/Plot";
import {
  Alert, Badge, Button, Card, DataTable, ErrorBox, Field, Input, KeyValue, MultiSelect, PageHeader, Select, Textarea,
} from "@/components/ui";
import { api } from "@/lib/api";
import { num, pval } from "@/lib/format";
import { useLoad, useSchema } from "@/lib/hooks";

export default function StatisticsPage() {
  return (
    <>
      <PageHeader title="Statistical Analysis" description="Hypothesis tests, confidence intervals, regression, Bayesian estimation and A/B testing â€” with assumption checks, effect sizes and plain-language interpretation." />
      <NeedDataset>{(id) => <Stats id={id} />}</NeedDataset>
    </>
  );
}

const PARAM_LABELS: Record<string, string> = {
  value: "Numeric variable", group: "Grouping variable", a: "Variable A", b: "Variable B", x: "Variable X", y: "Variable Y",
  target: "Dependent variable", predictors: "Predictors", metric: "Metric", control: "Control group value", mu: "Reference value (Î¼â‚€)",
  method: "Method", n: "Sample size", strata: "Strata column", columns: "Columns", levels: "Groups to compare",
};

function Stats({ id }: { id: number }) {
  const schema = useSchema(id);
  const catalog = useLoad<any[]>(() => api("/api/stats/catalog"), []);
  const [vars, setVars] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [recs, setRecs] = useState<any[] | null>(null);
  const [test, setTest] = useState("two_sample_t");
  const [params, setParams] = useState<Record<string, any>>({});
  const [alpha, setAlpha] = useState("0.05");
  const [result, setResult] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => { setVars([]); setRecs(null); setResult(null); setParams({}); }, [id]);

  async function recommend() {
    setErr(null);
    try { setRecs(await api(`/api/stats/${id}/recommend`, { body: { variables: vars, question } })); } catch (e) { setErr(e); }
  }
  function applyRec(r: any) {
    setTest(r.test);
    setParams(r.params);
    setResult(null);
  }
  async function run() {
    setBusy(true); setErr(null);
    try {
      const p = { ...params, alpha: Number(alpha) };
      setResult(await api(`/api/stats/${id}/run`, { body: { test, params: p } }));
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }

  const spec = catalog.data?.find((c) => c.id === test);
  const colOpts = (key: string) => {
    if (["value", "x", "y", "metric", "target"].includes(key) && test !== "regression" && test !== "ab_test") return schema.numeric;
    if (["group", "strata"].includes(key)) return schema.categorical;
    return schema.columns;
  };

  return (
    <div className="grid gap-6 xl:grid-cols-[380px_1fr]">
      <div className="space-y-6">
        <Card title="Test advisor" subtitle="Pick variables and describe your question â€” the advisor recommends appropriate tests">
          <div className="space-y-3">
            <MultiSelect options={schema.columns} value={vars} onChange={setVars} max={4} />
            <Textarea rows={2} placeholder="e.g. Do monthly charges differ between churned and retained customers?" value={question} onChange={(e) => setQuestion(e.target.value)} />
            <Button icon={<Wand2 className="h-4 w-4" />} onClick={recommend} disabled={!vars.length} className="w-full">Recommend tests</Button>
            {recs && (recs.length ? (
              <ul className="space-y-2">
                {recs.map((r, i) => (
                  <li key={i} className="rounded-lg border border-line p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-medium">{catalog.data?.find((c) => c.id === r.test)?.name ?? r.test}</span>
                      <Button size="sm" variant="ghost" onClick={() => applyRec(r)}>Use</Button>
                    </div>
                    <p className="text-xs text-muted">{r.why}</p>
                  </li>
                ))}
              </ul>
            ) : <p className="text-sm text-muted">No test fits this combination of variable types.</p>)}
          </div>
        </Card>
        <Card title="Configure test">
          <div className="space-y-3">
            <Field label="Test"><Select value={test} onChange={(e) => { setTest(e.target.value); setParams({}); setResult(null); }}
              options={(catalog.data ?? []).map((c) => ({ value: c.id, label: c.name }))} /></Field>
            {spec?.params.map((raw: string) => {
              const key = raw.replace("?", "");
              const optional = raw.endsWith("?");
              const label = `${PARAM_LABELS[key] ?? key}${optional ? " (optional)" : ""}`;
              if (key === "predictors" || key === "columns")
                return <Field key={key} label={label}><MultiSelect options={schema.columns.filter((c) => c !== params.target)} value={params[key] ?? []} onChange={(v) => setParams({ ...params, [key]: v })} /></Field>;
              if (key === "method")
                return <Field key={key} label={label}><Select value={params.method ?? "simple"} onChange={(e) => setParams({ ...params, method: e.target.value })} options={["simple", "systematic", "stratified"]} /></Field>;
              if (key === "mu" || key === "n" || key === "control")
                return <Field key={key} label={label}><Input type={key === "control" ? "text" : "number"} value={params[key] ?? ""} onChange={(e) => setParams({ ...params, [key]: key === "control" ? e.target.value : Number(e.target.value) })} /></Field>;
              return (
                <Field key={key} label={label}>
                  <Select value={params[key] ?? ""} onChange={(e) => setParams({ ...params, [key]: e.target.value || undefined })} placeholder="Choose column" options={colOpts(key)} />
                </Field>
              );
            })}
            <Field label="Significance level (Î±)"><Select value={alpha} onChange={(e) => setAlpha(e.target.value)} options={["0.01", "0.05", "0.10"]} /></Field>
            <Button variant="primary" className="w-full" loading={busy} onClick={run}>Run test</Button>
          </div>
        </Card>
      </div>
      <div className="space-y-6">
        <ErrorBox error={err} />
        {!result && !err && <Card><p className="py-10 text-center text-sm text-muted">Results, assumption checks and interpretation will appear here.</p></Card>}
        {result && <Result r={result} />}
      </div>
    </div>
  );
}

function Result({ r }: { r: any }) {
  const sig = r.significant;
  return (
    <>
      <Card title={r.test} actions={sig === true ? <Badge tone="ok">significant at Î± = {r.alpha}</Badge> : sig === false ? <Badge>not significant</Badge> : null}>
        <p className="text-sm leading-relaxed text-ink">{r.interpretation}</p>
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          <KeyValue items={[
            ["Statistic", num(r.statistic, 4)], ["p-value", pval(r.p_value)],
            ...(r.ci ? [["Confidence interval", `${num(r.ci[0], 4)} to ${num(r.ci[1], 4)}`] as [string, string]] : []),
            ...(r.effect_size ? [["Effect size", `${r.effect_size.name} = ${num(r.effect_size.value, 3)}${r.effect_size.label ? ` (${r.effect_size.label})` : ""}`] as [string, string]] : []),
            ...(r.n ? [["Observations", num(r.n)] as [string, string]] : []),
            ...(r.lift !== undefined && r.lift !== null ? [["Lift", `${(r.lift * 100).toFixed(2)}%`] as [string, string]] : []),
            ...(r.bayesian ? [["P(treatment better)", `${(r.bayesian.prob_treatment_better * 100).toFixed(1)}%`] as [string, string]] : []),
          ]} />
          {r.groups && (
            <DataTable columns={["Group", ...Object.keys(Object.values(r.groups)[0] as object)]}
              rows={Object.entries(r.groups).map(([k, v]: any) => [k, ...Object.values(v)])} maxHeight={200} />
          )}
          {r.variants && (
            <DataTable columns={["Variant", ...Object.keys(Object.values(r.variants)[0] as object)]}
              rows={Object.entries(r.variants).map(([k, v]: any) => [k, ...Object.values(v)])} maxHeight={200} />
          )}
        </div>
      </Card>
      {r.assumptions?.length > 0 && (
        <Card title="Assumptions & diagnostics">
          <ul className="space-y-2">
            {r.assumptions.map((a: any, i: number) => (
              <li key={i} className="flex gap-2 text-sm">
                {a.passed === true ? <CheckCircle2 className="mt-0.5 h-4 w-4 text-ok" /> : a.passed === false ? <XCircle className="mt-0.5 h-4 w-4 text-bad" /> : <CircleHelp className="mt-0.5 h-4 w-4 text-faint" />}
                <div><span className="font-medium text-ink">{a.name}</span><span className="ml-2 text-ink-2">{a.detail}</span></div>
              </li>
            ))}
          </ul>
          {r.assumptions.some((a: any) => a.passed === false) && <div className="mt-3"><Alert tone="warn">One or more assumptions are violated. Interpret the p-value with caution or use the suggested alternative test.</Alert></div>}
        </Card>
      )}
      {r.coefficients && (
        <Card title="Coefficients" subtitle={r.r_squared != null ? `RÂ² ${num(r.r_squared, 3)} Â· adj. RÂ² ${num(r.adj_r_squared, 3)} Â· AIC ${num(r.aic)}` : `Pseudo RÂ² ${num(r.pseudo_r_squared, 3)} Â· AIC ${num(r.aic)}`}>
          <DataTable columns={["Term", "Coefficient", "Std. error", "p-value", "CI low", "CI high", ...(r.coefficients[0]?.odds_ratio !== undefined ? ["Odds ratio"] : [])]}
            rows={r.coefficients.map((c: any) => [c.term, c.coef, c.std_err, pval(c.p_value), c.ci[0], c.ci[1], ...(c.odds_ratio !== undefined ? [c.odds_ratio] : [])])} />
        </Card>
      )}
      {r.posthoc?.length > 0 && (
        <Card title="Post-hoc comparisons (Tukey HSD)">
          <DataTable columns={Object.keys(r.posthoc[0])} rows={r.posthoc.map((p: any) => Object.values(p))} />
        </Card>
      )}
      {r.distribution_fits?.length > 0 && (
        <Card title="Distribution fit (by AIC)">
          <DataTable columns={["Distribution", "AIC", "KS statistic", "KS p-value"]} rows={r.distribution_fits.map((f: any) => [f.distribution, f.aic, f.ks_stat, pval(f.ks_p)])} />
        </Card>
      )}
      {r.comparison && (
        <Card title="Sample vs population">
          <DataTable columns={["Column", "Population mean", "Sample mean", "Relative error"]} rows={r.comparison.map((c: any) => [c.column, c.population_mean, c.sample_mean, c.relative_error])} />
        </Card>
      )}
      {r.posterior && (
        <Card title="Posterior">
          <KeyValue items={Object.entries(r.posterior).map(([k, v]) => [k.replace(/_/g, " "), typeof v === "object" ? JSON.stringify(v, (_, x) => typeof x === "number" ? Number(x.toPrecision(4)) : x) : num(v as number, 4)])} />
        </Card>
      )}
      {r.chart && <Card title="Visualisation"><Plot figure={r.chart} /></Card>}
    </>
  );
}
