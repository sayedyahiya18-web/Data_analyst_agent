"use client";

import { Download, GitMerge, Globe, Share2, Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";
import {
  Alert, Badge, Button, Card, Empty, ErrorBox, Field, Input, Modal, PageHeader, Select, Textarea, useToast, cx,
} from "@/components/ui";
import { api, Dataset, download } from "@/lib/api";
import { bytes, num, when } from "@/lib/format";
import { useLoad } from "@/lib/hooks";
import { useApp } from "@/lib/store";

export default function Workspace() {
  const { datasets, datasetId, setDatasetId, refreshDatasets, user } = useApp();
  const toast = useToast();
  const samples = useLoad<{ key: string; name: string; description: string }[]>(() => api("/api/samples"), []);
  const [uploading, setUploading] = useState(false);
  const [uploadErr, setUploadErr] = useState<unknown>(null);
  const [drag, setDrag] = useState(false);
  const [name, setName] = useState("");
  const [loadingSample, setLoadingSample] = useState<string | null>(null);
  const [modal, setModal] = useState<null | "merge" | "api" | { kind: "versions" | "share" | "delete"; ds: Dataset }>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const canWrite = user?.role !== "viewer";

  async function upload(file: File) {
    setUploading(true);
    setUploadErr(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", name || file.name.replace(/\.[^.]+$/, ""));
      const ds = await api<Dataset & { type_conversions: any[] }>("/api/datasets/upload", { form: fd });
      await refreshDatasets();
      setDatasetId(ds.id);
      setName("");
      toast(`Imported ${ds.name}: ${num(ds.n_rows)} rows × ${ds.n_cols} columns` +
        (ds.type_conversions.length ? ` (${ds.type_conversions.length} column types detected)` : ""));
    } catch (e) {
      setUploadErr(e);
    } finally {
      setUploading(false);
    }
  }

  async function loadSample(key: string) {
    setLoadingSample(key);
    try {
      const ds = await api<Dataset>(`/api/samples/${key}`, { method: "POST" });
      await refreshDatasets();
      setDatasetId(ds.id);
      toast(`Loaded ${ds.name}`);
    } catch (e) {
      toast(String((e as Error).message), "bad");
    } finally {
      setLoadingSample(null);
    }
  }

  return (
    <>
      <PageHeader title="Data Workspace" description="Import data from files, databases and APIs. Every dataset is versioned; originals are never overwritten."
        actions={canWrite && <>
          <Button icon={<Globe className="h-4 w-4" />} onClick={() => setModal("api")}>Import from API</Button>
          <Button icon={<GitMerge className="h-4 w-4" />} onClick={() => setModal("merge")} disabled={datasets.length < 2}>Merge datasets</Button>
        </>} />

      {canWrite && (
        <div className="mb-6 grid gap-6 lg:grid-cols-3">
          <Card title="Upload a file" subtitle="CSV, TSV, XLSX, XLS, JSON, JSON Lines or Parquet" className="lg:col-span-2">
            <div
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) upload(f); }}
              className={cx("flex flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors",
                drag ? "border-teal bg-teal-50" : "border-line-strong")}>
              <Upload className="mb-2 h-6 w-6 text-faint" />
              <p className="text-sm text-ink-2">Drag a file here, or</p>
              <div className="mt-3 flex items-center gap-2">
                <Input placeholder="Dataset name (optional)" value={name} onChange={(e) => setName(e.target.value)} className="w-56" />
                <Button variant="primary" loading={uploading} onClick={() => fileRef.current?.click()}>Choose file</Button>
              </div>
              <input ref={fileRef} type="file" hidden accept=".csv,.tsv,.txt,.xlsx,.xls,.json,.parquet"
                onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = ""; }} />
              <p className="mt-3 text-xs text-faint">Column types (numbers, dates, booleans) are detected automatically. Large CSVs are parsed with Polars.</p>
            </div>
            {uploadErr != null && <div className="mt-3"><ErrorBox error={uploadErr} /></div>}
          </Card>
          <Card title="Sample datasets" subtitle="Synthetic data for demonstration only">
            <div className="space-y-3">
              {(samples.data ?? []).map((s) => (
                <div key={s.key} className="rounded-lg border border-line p-3">
                  <div className="text-sm font-medium">{s.name}</div>
                  <div className="mt-0.5 text-xs text-muted">{s.description}</div>
                  <Button size="sm" className="mt-2" loading={loadingSample === s.key} onClick={() => loadSample(s.key)}>Load sample</Button>
                </div>
              ))}
            </div>
          </Card>
        </div>
      )}

      <Card title="Datasets" subtitle={`${datasets.length} available`} pad={false}>
        {datasets.length === 0 ? (
          <div className="p-5"><Empty title="No datasets yet">Upload a file or load a sample to begin.</Empty></div>
        ) : (
          <table className="w-full text-sm">
            <thead className="bg-canvas text-xs text-muted">
              <tr>{["Name", "Source", "Version", "Rows", "Columns", "Size", "Updated", ""].map((h) => <th key={h} className="px-4 py-2 text-left font-medium">{h}</th>)}</tr>
            </thead>
            <tbody>
              {datasets.map((d) => (
                <tr key={d.id} className={cx("border-t border-line", d.id === datasetId && "bg-navy-50/50")}>
                  <td className="px-4 py-2.5">
                    <button className="font-medium text-ink hover:text-navy" onClick={() => setDatasetId(d.id)}>{d.name}</button>
                    {d.id === datasetId && <Badge tone="navy">active</Badge>}
                    {!d.is_owner && <span className="ml-1"><Badge>shared</Badge></span>}
                    {d.description && <div className="max-w-md truncate text-xs text-muted">{d.description}</div>}
                  </td>
                  <td className="px-4 py-2.5"><Badge>{d.source_type}</Badge></td>
                  <td className="px-4 py-2.5">
                    <button className="text-navy hover:underline" onClick={() => setModal({ kind: "versions", ds: d })}>v{d.current_version}</button>
                    {d.pending_versions.length > 0 && <span className="ml-1"><Badge tone="warn">{d.pending_versions.length} pending</Badge></span>}
                  </td>
                  <td className="px-4 py-2.5 tabular-nums">{num(d.n_rows)}</td>
                  <td className="px-4 py-2.5 tabular-nums">{d.n_cols}</td>
                  <td className="px-4 py-2.5 text-muted">{bytes(d.size_bytes)}</td>
                  <td className="px-4 py-2.5 text-muted">{when(d.updated_at)}</td>
                  <td className="px-4 py-2.5">
                    <div className="flex justify-end gap-1">
                      <IconBtn title="Download CSV" onClick={() => download(`/api/datasets/${d.id}/download?fmt=csv`, `${d.name}.csv`)}><Download className="h-4 w-4" /></IconBtn>
                      {d.is_owner && canWrite && <IconBtn title="Share" onClick={() => setModal({ kind: "share", ds: d })}><Share2 className="h-4 w-4" /></IconBtn>}
                      {d.is_owner && canWrite && <IconBtn title="Delete" onClick={() => setModal({ kind: "delete", ds: d })}><Trash2 className="h-4 w-4 text-bad" /></IconBtn>}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Card>

      {modal === "merge" && <MergeModal onClose={() => setModal(null)} />}
      {modal === "api" && <ApiModal onClose={() => setModal(null)} />}
      {typeof modal === "object" && modal?.kind === "versions" && <VersionsModal ds={modal.ds} onClose={() => setModal(null)} />}
      {typeof modal === "object" && modal?.kind === "share" && <ShareModal ds={modal.ds} onClose={() => setModal(null)} />}
      {typeof modal === "object" && modal?.kind === "delete" && <DeleteModal ds={modal.ds} onClose={() => setModal(null)} />}
    </>
  );
}

function IconBtn(props: React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return <button {...props} className="rounded-md p-1.5 text-muted hover:bg-canvas hover:text-ink" />;
}

function MergeModal({ onClose }: { onClose: () => void }) {
  const { datasets, refreshDatasets, setDatasetId } = useApp();
  const toast = useToast();
  const [left, setLeft] = useState(String(datasets[0]?.id ?? ""));
  const [right, setRight] = useState(String(datasets[1]?.id ?? ""));
  const [how, setHow] = useState("inner");
  const [lk, setLk] = useState("");
  const [rk, setRk] = useState("");
  const [name, setName] = useState("");
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const lcols = useLoad<any>(left ? () => api(`/api/datasets/${left}/schema`) : null, [left]);
  const rcols = useLoad<any>(right ? () => api(`/api/datasets/${right}/schema`) : null, [right]);
  const opts = datasets.map((d) => ({ value: d.id, label: d.name }));
  async function go() {
    setBusy(true); setErr(null);
    try {
      const r = await api("/api/datasets/merge", { body: {
        left_id: Number(left), right_id: Number(right), how, name: name || undefined,
        left_on: how === "concat" ? null : [lk], right_on: how === "concat" ? null : [rk] } });
      await refreshDatasets(); setDatasetId(r.id);
      toast(`Merged: ${num(r.rows_left)} + ${num(r.rows_right)} → ${num(r.rows_out)} rows`);
      onClose();
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <Modal open title="Merge datasets" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={busy} onClick={go} disabled={how !== "concat" && (!lk || !rk)}>Create merged dataset</Button></>}>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Left dataset"><Select value={left} onChange={(e) => setLeft(e.target.value)} options={opts} /></Field>
        <Field label="Right dataset"><Select value={right} onChange={(e) => setRight(e.target.value)} options={opts} /></Field>
        <Field label="Join type" className="col-span-2"><Select value={how} onChange={(e) => setHow(e.target.value)} options={[
          { value: "inner", label: "Inner join (matching rows only)" }, { value: "left", label: "Left join" },
          { value: "right", label: "Right join" }, { value: "outer", label: "Full outer join" }, { value: "concat", label: "Append rows (concatenate)" }]} /></Field>
        {how !== "concat" && <>
          <Field label="Left key"><Select value={lk} onChange={(e) => setLk(e.target.value)} placeholder="Choose column" options={(lcols.data?.columns ?? []).map((c: any) => c.name)} /></Field>
          <Field label="Right key"><Select value={rk} onChange={(e) => setRk(e.target.value)} placeholder="Choose column" options={(rcols.data?.columns ?? []).map((c: any) => c.name)} /></Field>
        </>}
        <Field label="New dataset name" className="col-span-2"><Input value={name} onChange={(e) => setName(e.target.value)} placeholder="Optional" /></Field>
      </div>
      {err != null && <div className="mt-3"><ErrorBox error={err} /></div>}
    </Modal>
  );
}

function ApiModal({ onClose }: { onClose: () => void }) {
  const { refreshDatasets, setDatasetId } = useApp();
  const toast = useToast();
  const [url, setUrl] = useState("");
  const [name, setName] = useState("");
  const [path, setPath] = useState("");
  const [headers, setHeaders] = useState("");
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  async function go() {
    setBusy(true); setErr(null);
    try {
      const h = headers.trim() ? JSON.parse(headers) : undefined;
      const r = await api("/api/ingest/api", { body: { url, name: name || "API dataset", record_path: path || undefined, headers: h } });
      await refreshDatasets(); setDatasetId(r.id); toast(`Imported ${num(r.n_rows)} records`); onClose();
    } catch (e) { setErr(e); } finally { setBusy(false); }
  }
  return (
    <Modal open title="Import from a REST API" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={busy} onClick={go} disabled={!url}>Import</Button></>}>
      <div className="space-y-3">
        <Field label="URL" hint="GET request returning JSON (list of records or an envelope) or CSV"><Input value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://api.example.com/v1/orders" /></Field>
        <Field label="Dataset name"><Input value={name} onChange={(e) => setName(e.target.value)} /></Field>
        <Field label="Record path" hint="Dot path to the list of records, e.g. data.items (optional)"><Input value={path} onChange={(e) => setPath(e.target.value)} /></Field>
        <Field label="Headers (JSON)" hint='e.g. {"Authorization": "Bearer …"} — sent only for this request'><Textarea rows={2} value={headers} onChange={(e) => setHeaders(e.target.value)} /></Field>
        {err != null && <ErrorBox error={err} />}
      </div>
    </Modal>
  );
}

function VersionsModal({ ds, onClose }: { ds: Dataset; onClose: () => void }) {
  const { refreshDatasets } = useApp();
  const toast = useToast();
  const detail = useLoad<any>(() => api(`/api/datasets/${ds.id}`), [ds.id]);
  async function act(path: string, method: "POST" | "DELETE", msg: string) {
    try { await api(path, { method }); toast(msg); detail.reload(); refreshDatasets(); } catch (e) { toast((e as Error).message, "bad"); }
  }
  const versions = detail.data?.versions ?? [];
  return (
    <Modal open wide title={`Versions — ${ds.name}`} onClose={onClose}>
      <p className="mb-3 text-sm text-muted">Each cleaning or transformation creates a new immutable version. New versions only become current once you approve them.</p>
      <div className="space-y-2">
        {[...versions].reverse().map((v: any) => (
          <div key={v.version} className="rounded-lg border border-line p-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="font-medium">v{v.version}</span>
                {v.version === detail.data.current_version && <Badge tone="navy">current</Badge>}
                {!v.approved && <Badge tone="warn">pending approval</Badge>}
                <span className="text-xs text-muted">{num(v.n_rows)} rows × {v.n_cols} cols · {when(v.created_at)}</span>
              </div>
              <div className="flex gap-1.5">
                {!v.approved && <Button size="sm" variant="primary" onClick={() => act(`/api/datasets/${ds.id}/versions/${v.version}/approve`, "POST", `v${v.version} approved and set as current`)}>Approve</Button>}
                {v.approved && v.version !== detail.data.current_version && <Button size="sm" onClick={() => act(`/api/datasets/${ds.id}/current/${v.version}`, "POST", `Switched to v${v.version}`)}>Make current</Button>}
                {v.version !== 1 && v.version !== detail.data.current_version && <Button size="sm" variant="danger" onClick={() => act(`/api/datasets/${ds.id}/versions/${v.version}`, "DELETE", `v${v.version} discarded`)}>Discard</Button>}
              </div>
            </div>
            <div className="mt-1 text-xs text-ink-2">{v.note}</div>
            {v.operations?.length > 0 && (
              <ul className="mt-1.5 list-inside list-disc text-xs text-muted">
                {v.operations.slice(0, 8).map((o: any, i: number) => <li key={i}>{o.op}{o.column ? ` · ${o.column}` : ""}: {o.detail}</li>)}
              </ul>
            )}
          </div>
        ))}
      </div>
    </Modal>
  );
}

function ShareModal({ ds, onClose }: { ds: Dataset; onClose: () => void }) {
  const toast = useToast();
  const [emails, setEmails] = useState("");
  const [busy, setBusy] = useState(false);
  async function go() {
    setBusy(true);
    try {
      await api(`/api/datasets/${ds.id}`, { method: "PATCH", body: { shared_with_emails: emails.split(/[,\s]+/).filter(Boolean) } });
      toast("Sharing updated"); onClose();
    } catch (e) { toast((e as Error).message, "bad"); } finally { setBusy(false); }
  }
  return (
    <Modal open title={`Share — ${ds.name}`} onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" loading={busy} onClick={go}>Save</Button></>}>
      <Field label="Grant read access to (emails)" hint="Comma-separated. Shared users can view and analyse but not modify. Leave empty to revoke all.">
        <Textarea rows={3} value={emails} onChange={(e) => setEmails(e.target.value)} />
      </Field>
    </Modal>
  );
}

function DeleteModal({ ds, onClose }: { ds: Dataset; onClose: () => void }) {
  const { refreshDatasets } = useApp();
  const toast = useToast();
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  async function go() {
    setBusy(true);
    try { await api(`/api/datasets/${ds.id}?confirm=true`, { method: "DELETE" }); await refreshDatasets(); toast(`${ds.name} deleted`); onClose(); }
    catch (e) { toast((e as Error).message, "bad"); } finally { setBusy(false); }
  }
  return (
    <Modal open title="Delete dataset" onClose={onClose} footer={<><Button onClick={onClose}>Cancel</Button><Button variant="danger" loading={busy} disabled={confirm !== ds.name} onClick={go}>Delete permanently</Button></>}>
      <Alert tone="bad" title="This cannot be undone">All versions of <b>{ds.name}</b> will be removed. Analyses and models that reference it are kept.</Alert>
      <Field label={`Type "${ds.name}" to confirm`} className="mt-3"><Input value={confirm} onChange={(e) => setConfirm(e.target.value)} /></Field>
    </Modal>
  );
}
