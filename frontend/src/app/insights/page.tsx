"use client";

import { Lightbulb, Target } from "lucide-react";
import { useState } from "react";
import { NeedDataset } from "@/components/NeedDataset";
import { Plot } from "@/components/Plot";
import { Alert, Badge, Button, Card, DataTable, ErrorBox, Field, MultiSelect, PageHeader, Select, severityTone } from "@/components/ui";
import { api } from "@/lib/api";
import { useSchema } from "@/lib/hooks";

export default function InsightsPage() {
  return (
    <>
      <PageHeader title="Insights & Recommendations" description="Detects significant changes, decomposes them by segment (root cause), surfaces drivers and anomalies, and turns evidence into recommended actions." />
      <NeedDataset>{(id) => <Insights id={id} />}</NeedDataset>
    </>
  );
}

function Insights({ id }: { id: number }) {
  const schema = useSchema(id);
  const [metric, setMetric] = useState("");
  const [dateCol, setDateCol] = useState("");
  const [dims, setDims] = useState<string[]>([]);
  const [r, setR] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  async function run() {
    setBusy(true); setErr(null);
    try {
      setR(await api(`/api/insights/${id}/run`, { body: { metric: metric || null, date_col: dateCol || null, dimensions: dims.length ? dims : null } }));
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  const chartFor = (iid: string) => r?.charts.find((c: any) => c.id === iid)?.figure;
  return (
    <div className="space-y-6">
      <Card title="Analysis scope">
        <div className="grid gap-3 md:grid-cols-[1fr_1fr_2fr_auto] md:items-end">
          <Field label="Metric"><Select value={metric} onChange={(e) => setMetric(e.target.value)} placeholder="Auto (e.g. revenue)" options={schema.numeric} /></Field>
          <Field label="Time column"><Select value={dateCol} onChange={(e) => setDateCol(e.target.value)} placeholder="Auto" options={schema.datetime} /></Field>
          <Field label="Dimensions for root-cause analysis"><MultiSelect options={schema.categorical} value={dims} onChange={setDims} /></Field>
          <Button variant="primary" loading={busy} onClick={run} icon={<Lightbulb className="h-4 w-4" />}>Generate insights</Button>
        </div>
      </Card>
      <ErrorBox error={err} />
      {r && (
        <>
          <Alert tone="info">{r.caveat}</Alert>
          {r.recommendations.length > 0 && (
            <Card title="Recommended actions" subtitle="Each recommendation cites the insight(s) that support it">
              <ul className="space-y-2.5">
                {r.recommendations.map((rec: any, i: number) => (
                  <li key={i} className="flex gap-3">
                    <Target className="mt-0.5 h-4 w-4 shrink-0 text-teal" />
                    <div className="text-sm">
                      <span className="text-ink">{rec.text}</span>
                      <span className="ml-2"><Badge tone={rec.priority === "high" ? "bad" : rec.priority === "medium" ? "warn" : "neutral"}>{rec.priority}</Badge></span>
                      <span className="ml-1.5 text-xs text-muted">evidence: {rec.evidence.join(", ")}</span>
                    </div>
                  </li>
                ))}
              </ul>
            </Card>
          )}
          <div className="grid gap-4 lg:grid-cols-2">
            {r.insights.map((i: any) => (
              <Card key={i.id} title={<span><span className="mr-2 text-faint">{i.id}</span>{i.title}</span>} actions={<><Badge>{i.type.replace("_", " ")}</Badge><Badge tone={severityTone(i.severity)}>{i.severity}</Badge></>}>
                <p className="text-sm leading-relaxed text-ink-2">{i.explanation}</p>
                {chartFor(i.id) && <div className="mt-3"><Plot figure={chartFor(i.id)} height={260} /></div>}
              </Card>
            ))}
          </div>
          {r.root_cause.length > 0 && (
            <Card title="Change decomposition by segment" subtitle="How each segment contributed to the latest period-over-period change">
              <div className="grid gap-4 lg:grid-cols-2">
                {r.root_cause.map((rc: any) => (
                  <div key={rc.dimension}>
                    <div className="mb-1.5 text-sm font-medium">{rc.dimension}</div>
                    <DataTable columns={["Segment", "Previous", "Current", "Change", "Share of change"]}
                      rows={rc.segments.map((s: any) => [s.segment, s.previous, s.current, s.delta, `${(s.share_of_change * 100).toFixed(1)}%`])} maxHeight={260} />
                  </div>
                ))}
              </div>
            </Card>
          )}
        </>
      )}
      {!r && !busy && <Card><p className="py-10 text-center text-sm text-muted">Leave fields on auto to let the engine choose the main metric, time axis and dimensions.</p></Card>}
    </div>
  );
}
