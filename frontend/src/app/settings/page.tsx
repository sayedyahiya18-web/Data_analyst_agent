"use client";

import { useEffect, useState } from "react";
import { Alert, Badge, Button, Card, DataTable, ErrorBox, Field, Input, KeyValue, PageHeader, Select, Spinner, Tabs, useToast } from "@/components/ui";
import { api, download } from "@/lib/api";
import { bytes, when } from "@/lib/format";
import { useLoad } from "@/lib/hooks";
import { useApp } from "@/lib/store";

export default function SettingsPage() {
  const { user } = useApp();
  const [tab, setTab] = useState<"ai" | "system" | "users" | "audit" | "backup">("ai");
  const tabs: { id: typeof tab; label: string }[] = [{ id: "ai", label: "AI & integrations" }, { id: "system", label: "System" }];
  if (user?.role === "admin") tabs.push({ id: "users", label: "Users & roles" }, { id: "audit", label: "Audit log" }, { id: "backup", label: "Backup" });
  return (
    <>
      <PageHeader title="Settings & API Integrations" description="Configure the language model used for planning and narration, and manage users, auditing and backups." />
      <Tabs value={tab} onChange={setTab} tabs={tabs} />
      {tab === "ai" && <AiSettings />}
      {tab === "system" && <SystemInfo />}
      {tab === "users" && <Users />}
      {tab === "audit" && <Audit />}
      {tab === "backup" && <Backup />}
    </>
  );
}

function AiSettings() {
  const s = useLoad<any>(() => api("/api/settings"), []);
  const toast = useToast();
  const [form, setForm] = useState<any>({});
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [test, setTest] = useState<any>(null);
  useEffect(() => { if (s.data) setForm(s.data); }, [s.data]);
  async function save(clear = false) {
    setBusy(true);
    try {
      const r = await api("/api/settings", { method: "PUT", body: { llm_provider: form.llm_provider, openai_model: form.openai_model, openai_base_url: form.openai_base_url,
        ollama_base_url: form.ollama_base_url, ollama_model: form.ollama_model, openai_key: key || null, clear_openai_key: clear } });
      s.setData(r); setKey(""); toast("Settings saved");
    } catch (e) { toast((e as Error).message, "bad"); } finally { setBusy(false); }
  }
  async function runTest() {
    setTest(null);
    setTest(await api("/api/settings/test-llm", { method: "POST" }));
  }
  if (s.loading && !s.data) return <Spinner />;
  return (
    <div className="grid gap-6 xl:grid-cols-[1fr_380px]">
      <Card title="Language model">
        <div className="space-y-4">
          <Alert tone="info">The LLM plans analyses and writes narratives. All numbers are computed by deterministic code in the sandbox and verified. Without an LLM, a built-in deterministic planner handles common questions.</Alert>
          <Field label="Provider"><Select value={form.llm_provider ?? "auto"} onChange={(e) => setForm({ ...form, llm_provider: e.target.value })} options={[
            { value: "auto", label: "Auto (OpenAI key if set, else local Ollama, else built-in planner)" }, { value: "openai", label: "OpenAI / OpenAI-compatible API" },
            { value: "ollama", label: "Local model via Ollama" }, { value: "none", label: "None — built-in deterministic planner only" }]} /></Field>
          <div className="grid gap-4 md:grid-cols-2">
            <Field label="OpenAI API key" hint={form.openai_key ? `Stored (encrypted): ${form.openai_key}` : form.env_openai_key ? "Using key from server environment" : "Not set"}>
              <Input type="password" value={key} onChange={(e) => setKey(e.target.value)} placeholder={form.openai_key ? "Enter a new key to replace" : "sk-…"} autoComplete="off" />
            </Field>
            <Field label="Model"><Input value={form.openai_model ?? ""} onChange={(e) => setForm({ ...form, openai_model: e.target.value })} /></Field>
            <Field label="API base URL" hint="Change for Azure OpenAI or other compatible endpoints" className="md:col-span-2"><Input value={form.openai_base_url ?? ""} onChange={(e) => setForm({ ...form, openai_base_url: e.target.value })} /></Field>
            <Field label="Ollama URL"><Input value={form.ollama_base_url ?? ""} onChange={(e) => setForm({ ...form, ollama_base_url: e.target.value })} /></Field>
            <Field label="Ollama model"><Input value={form.ollama_model ?? ""} onChange={(e) => setForm({ ...form, ollama_model: e.target.value })} /></Field>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button variant="primary" loading={busy} onClick={() => save(false)}>Save</Button>
            <Button onClick={runTest}>Test connection</Button>
            {form.openai_key && <Button variant="danger" onClick={() => save(true)}>Remove stored key</Button>}
          </div>
          {test && <Alert tone={test.ok ? "ok" : "bad"} title={test.engine}>{test.ok ? `Responded: "${test.reply}"` : test.error}</Alert>}
        </div>
      </Card>
      <Card title="Active engine"><div className="text-sm font-medium text-navy">{s.data?.active_engine}</div><p className="mt-1 text-xs text-muted">Used by the AI Data Analyst and the Autonomous Analyst.</p></Card>
    </div>
  );
}

function SystemInfo() {
  const s = useLoad<any>(() => api("/api/settings"), []);
  if (!s.data) return <Spinner />;
  return (
    <Card title="Runtime">
      <KeyValue items={[["Metadata database", s.data.database], ["Background jobs", s.data.background], ["Experiment tracking", s.data.mlflow ? "MLflow enabled" : "MLflow not configured"],
        ["Sandbox time limit", `${s.data.sandbox.timeout_s}s`], ["Sandbox memory limit", `${s.data.sandbox.memory_mb} MB`]]} />
    </Card>
  );
}

function Users() {
  const { user } = useApp();
  const u = useLoad<any[]>(() => api("/api/auth/users"), []);
  const toast = useToast();
  async function patch(id: number, body: any) {
    try { await api(`/api/auth/users/${id}`, { method: "PATCH", body }); u.reload(); toast("User updated"); } catch (e) { toast((e as Error).message, "bad"); }
  }
  return (
    <Card title="Users" subtitle="admin: full access · analyst: create and modify own data and models · viewer: read and analyse only" pad={false}>
      <table className="w-full text-sm">
        <thead className="bg-canvas text-xs text-muted"><tr>{["Email", "Name", "Role", "Status", "Joined"].map((h) => <th key={h} className="px-4 py-2 text-left font-medium">{h}</th>)}</tr></thead>
        <tbody>
          {(u.data ?? []).map((x) => (
            <tr key={x.id} className="border-t border-line">
              <td className="px-4 py-2">{x.email}</td>
              <td className="px-4 py-2 text-muted">{x.full_name}</td>
              <td className="px-4 py-2"><Select className="w-32" value={x.role} disabled={x.id === user?.id} onChange={(e) => patch(x.id, { role: e.target.value })} options={["admin", "analyst", "viewer"]} /></td>
              <td className="px-4 py-2">
                <button disabled={x.id === user?.id} onClick={() => patch(x.id, { is_active: !x.is_active })}><Badge tone={x.is_active ? "ok" : "bad"}>{x.is_active ? "active" : "disabled"}</Badge></button>
              </td>
              <td className="px-4 py-2 text-muted">{when(x.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

function Audit() {
  const a = useLoad<any[]>(() => api("/api/audit?limit=300"), []);
  if (a.loading && !a.data) return <Spinner />;
  return (
    <Card title="Audit log" subtitle="Security-relevant actions: logins, imports, deletions, exports, sandbox executions, settings changes" pad={false}>
      <div className="p-4">
        <ErrorBox error={a.error} />
        <DataTable numberAlign={false} maxHeight={600} columns={["When", "User", "Action", "Target", "Detail"]}
          rows={(a.data ?? []).map((x) => [new Date(x.created_at + (x.created_at.endsWith("Z") ? "" : "Z")).toLocaleString(), x.user ?? "—", x.action, x.target, JSON.stringify(x.detail)])} />
      </div>
    </Card>
  );
}

function Backup() {
  const list = useLoad<any[]>(() => api("/api/backups"), []);
  const toast = useToast();
  const [busy, setBusy] = useState(false);
  async function run() {
    setBusy(true);
    try { const r = await api("/api/backup", { method: "POST" }); toast(`Backup ${r.file} created`); if (r.note) toast(r.note, "info"); list.reload(); }
    catch (e) { toast((e as Error).message, "bad"); } finally { setBusy(false); }
  }
  return (
    <Card title="Backup & recovery" subtitle="Archives the metadata database (SQLite) plus all dataset versions, models and report files"
      actions={<Button variant="primary" loading={busy} onClick={run}>Create backup</Button>}>
      <p className="mb-3 text-sm text-muted">To restore, stop the backend and extract the archive into <code className="rounded bg-canvas px-1">backend/data/</code> (rename platform.db accordingly). For PostgreSQL deployments, also use pg_dump/pg_restore.</p>
      <ul className="divide-y divide-line">
        {(list.data ?? []).map((b) => (
          <li key={b.file} className="flex items-center justify-between py-2 text-sm">
            <span>{b.file} <span className="text-muted">· {bytes(b.size_bytes)}</span></span>
            <Button size="sm" onClick={() => download(`/api/backups/${b.file}`, b.file)}>Download</Button>
          </li>
        ))}
        {list.data?.length === 0 && <li className="py-2 text-sm text-muted">No backups yet.</li>}
      </ul>
    </Card>
  );
}
