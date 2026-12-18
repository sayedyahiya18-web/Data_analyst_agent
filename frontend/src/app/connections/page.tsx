"use client";

import { Database, Plug, Trash2 } from "lucide-react";
import { useState } from "react";
import { Alert, Badge, Button, Card, ErrorBox, Field, Input, Modal, PageHeader, Select, Spinner, Textarea, useToast } from "@/components/ui";
import { api } from "@/lib/api";
import { num, when } from "@/lib/format";
import { useLoad } from "@/lib/hooks";
import { useApp } from "@/lib/store";

const KINDS = [
  { value: "postgresql", label: "PostgreSQL", ph: "postgresql://user:password@host:5432/dbname" },
  { value: "mysql", label: "MySQL", ph: "mysql+pymysql://user:password@host:3306/dbname" },
  { value: "mongodb", label: "MongoDB", ph: "mongodb://user:password@host:27017" },
  { value: "sqlite", label: "SQLite file", ph: "sqlite:///C:/path/to/file.db" },
  { value: "api", label: "REST API", ph: "https://api.example.com/v1/records" },
];

export default function ConnectionsPage() {
  const list = useLoad<any[]>(() => api("/api/connections"), []);
  const toast = useToast();
  const [kind, setKind] = useState("postgresql");
  const [name, setName] = useState("");
  const [url, setUrl] = useState("");
  const [database, setDatabase] = useState("");
  const [test, setTest] = useState<any>(null);
  const [busy, setBusy] = useState<"test" | "save" | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [importFrom, setImportFrom] = useState<any>(null);
  const spec = KINDS.find((k) => k.value === kind)!;

  async function runTest() {
    setBusy("test"); setTest(null);
    try { setTest(await api("/api/connections/test", { body: { name: name || "test", kind, url, database: database || null } })); } finally { setBusy(null); }
  }
  async function save() {
    setBusy("save"); setErr(null);
    try {
      await api("/api/connections", { body: { name: name || spec.label, kind, url, database: database || null } });
      toast("Connection saved (credentials encrypted at rest)"); setUrl(""); setName(""); setTest(null); list.reload();
    } catch (e) { setErr(e); } finally { setBusy(null); }
  }
  async function remove(id: number) {
    if (!window.confirm("Remove this connection?")) return;
    await api(`/api/connections/${id}`, { method: "DELETE" }); list.reload();
  }
  return (
    <>
      <PageHeader title="Database Connections" description="Connect PostgreSQL, MySQL, MongoDB, SQLite or REST APIs and import tables or query results as versioned datasets. External queries are read-only." />
      <div className="grid gap-6 xl:grid-cols-[400px_1fr]">
        <Card title="New connection">
          <div className="space-y-3">
            <Field label="Type"><Select value={kind} onChange={(e) => { setKind(e.target.value); setTest(null); }} options={KINDS} /></Field>
            <Field label="Name"><Input value={name} onChange={(e) => setName(e.target.value)} placeholder={`My ${spec.label}`} /></Field>
            <Field label={kind === "api" ? "URL" : "Connection string"} hint="Stored encrypted; never shown again after saving">
              <Input value={url} onChange={(e) => setUrl(e.target.value)} placeholder={spec.ph} type={kind === "api" ? "text" : "password"} />
            </Field>
            {kind === "mongodb" && <Field label="Database"><Input value={database} onChange={(e) => setDatabase(e.target.value)} /></Field>}
            <div className="flex gap-2">
              <Button loading={busy === "test"} onClick={runTest} disabled={!url}>Test</Button>
              <Button variant="primary" loading={busy === "save"} onClick={save} disabled={!url}>Save connection</Button>
            </div>
            {test && (test.ok
              ? <Alert tone="ok" title="Connection successful">{test.items.length ? `Found: ${test.items.slice(0, 8).join(", ")}${test.items.length > 8 ? "…" : ""}` : "Connected."}</Alert>
              : <Alert tone="bad" title="Connection failed">{test.error}</Alert>)}
            <ErrorBox error={err} />
          </div>
        </Card>
        <Card title="Saved connections" pad={false}>
          {list.loading && !list.data ? <div className="px-5"><Spinner /></div> : (list.data ?? []).length === 0 ? (
            <div className="flex items-center gap-3 p-5 text-sm text-muted"><Plug className="h-5 w-5" /> No connections yet.</div>
          ) : (
            <ul className="divide-y divide-line">
              {list.data!.map((c) => (
                <li key={c.id} className="flex items-center justify-between px-5 py-3">
                  <div className="flex items-center gap-3">
                    <Database className="h-4 w-4 text-faint" />
                    <div><div className="text-sm font-medium">{c.name}</div><div className="text-xs text-muted">{KINDS.find((k) => k.value === c.kind)?.label} · added {when(c.created_at)}</div></div>
                  </div>
                  <div className="flex gap-2">
                    <Button size="sm" variant="primary" onClick={() => setImportFrom(c)}>Import data</Button>
                    <button className="p-1.5 text-faint hover:text-bad" onClick={() => remove(c.id)}><Trash2 className="h-4 w-4" /></button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      {importFrom && <ImportModal conn={importFrom} onClose={() => setImportFrom(null)} />}
    </>
  );
}

function ImportModal({ conn, onClose }: { conn: any; onClose: () => void }) {
  const { refreshDatasets, setDatasetId } = useApp();
  const toast = useToast();
  const objects = useLoad<any>(() => api(`/api/connections/${conn.id}/objects`), [conn.id]);
  const [mode, setMode] = useState<"table" | "query">("table");
  const [table, setTable] = useState("");
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("");
  const [recordPath, setRecordPath] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<unknown>(null);
  const isSql = ["postgresql", "mysql", "sqlite"].includes(conn.kind);
  async function go() {
    setBusy(true); setErr(null);
    try {
      const body: any = { name: name || table || `${conn.name} import` };
      if (isSql) { if (mode === "table") body.table = table; else body.query = query; }
      else if (conn.kind === "mongodb") { body.collection = table; body.filter_json = filter || null; }
      else body.record_path = recordPath || null;
      const ds = await api(`/api/connections/${conn.id}/import`, { body });
      await refreshDatasets(); setDatasetId(ds.id); toast(`Imported ${num(ds.n_rows)} rows into ${ds.name}`); onClose();
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <Modal open title={`Import from ${conn.name}`} onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={busy} onClick={go}>Import as dataset</Button></>}>
      <div className="space-y-3">
        {objects.loading && <Spinner label="Connecting…" />}
        <ErrorBox error={objects.error} />
        {isSql && <Field label="Source"><Select value={mode} onChange={(e) => setMode(e.target.value as any)} options={[{ value: "table", label: "Table or view" }, { value: "query", label: "SQL query (read-only SELECT)" }]} /></Field>}
        {(conn.kind === "mongodb" || (isSql && mode === "table")) && (
          <Field label={conn.kind === "mongodb" ? "Collection" : "Table"}><Select value={table} onChange={(e) => setTable(e.target.value)} placeholder="Choose" options={objects.data?.items ?? []} /></Field>
        )}
        {isSql && mode === "query" && <Field label="Query"><Textarea rows={5} className="font-mono text-xs" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="SELECT * FROM orders WHERE order_date >= '2024-01-01'" /></Field>}
        {conn.kind === "mongodb" && <Field label="Filter (JSON, optional)"><Input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder='{"status": "active"}' /></Field>}
        {conn.kind === "api" && <Field label="Record path (optional)"><Input value={recordPath} onChange={(e) => setRecordPath(e.target.value)} placeholder="data.items" /></Field>}
        <Field label="Dataset name"><Input value={name} onChange={(e) => setName(e.target.value)} /></Field>
        <Badge>Imported data becomes version 1 of a new dataset</Badge>
        <ErrorBox error={err} />
      </div>
    </Modal>
  );
}
