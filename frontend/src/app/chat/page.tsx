"use client";

import { Bot, ChevronDown, ChevronRight, Code2, Play, Plus, Send, ShieldAlert, ShieldCheck, Trash2, User as UserIcon } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { NeedDataset } from "@/components/NeedDataset";
import { Plot } from "@/components/Plot";
import { Badge, Button, DataTable, ErrorBox, KeyValue, Markdown, PageHeader, Textarea, cx, useToast } from "@/components/ui";
import { api } from "@/lib/api";
import { when } from "@/lib/format";
import { useLoad } from "@/lib/hooks";

export default function ChatPage() {
  return (
    <>
      <PageHeader title="AI Data Analyst" description="Ask questions in plain language. The analyst writes Python or SQL, runs it in an isolated sandbox, and explains the actual result. Every cited number is checked against the output." />
      <NeedDataset>{(id) => <Chat datasetId={id} />}</NeedDataset>
    </>
  );
}

interface Msg { id: number; role: "user" | "assistant"; content: string; payload: any; created_at: string }

function Chat({ datasetId }: { datasetId: number }) {
  const sessions = useLoad<any[]>(() => api(`/api/chat/sessions?dataset_id=${datasetId}`), [datasetId]);
  const suggestions = useLoad<string[]>(() => api(`/api/chat/suggestions/${datasetId}`), [datasetId]);
  const [sid, setSid] = useState<number | null>(null);
  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<unknown>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const tmpId = useRef(0);

  useEffect(() => { setSid(null); setMessages([]); }, [datasetId]);
  useEffect(() => {
    if (sid === null && sessions.data?.length) setSid(sessions.data[0].id);
  }, [sessions.data, sid]);
  useEffect(() => {
    if (!sid) return;
    api(`/api/chat/sessions/${sid}`).then((s) => setMessages(s.messages)).catch(setErr);
  }, [sid]);
  useEffect(() => endRef.current?.scrollIntoView({ behavior: "smooth" }), [messages, busy]);

  async function newSession() {
    const s = await api("/api/chat/sessions", { body: { dataset_id: datasetId } });
    await sessions.reload();
    setSid(s.id);
    setMessages([]);
    return s.id as number;
  }
  async function send(text: string) {
    const q = text.trim();
    if (!q || busy) return;
    setBusy(true); setErr(null); setInput("");
    tmpId.current -= 1;
    const tmp: Msg = { id: tmpId.current, role: "user", content: q, payload: {}, created_at: new Date().toISOString() };
    setMessages((m) => [...m, tmp]);
    try {
      const id = sid ?? (await newSession());
      const r = await api(`/api/chat/sessions/${id}/messages`, { body: { content: q } });
      setMessages((m) => [...m.filter((x) => x.id !== tmp.id), r.user, r.assistant]);
      sessions.reload();
    } catch (e) {
      setErr(e);
      setMessages((m) => m.filter((x) => x.id !== tmp.id));
      setInput(q);
    } finally { setBusy(false); }
  }
  async function remove(id: number) {
    await api(`/api/chat/sessions/${id}`, { method: "DELETE" });
    if (id === sid) { setSid(null); setMessages([]); }
    sessions.reload();
  }

  return (
    <div className="grid h-[calc(100vh-190px)] min-h-[520px] gap-4 lg:grid-cols-[240px_1fr]">
      <aside className="hidden flex-col overflow-hidden rounded-xl border border-line bg-surface lg:flex">
        <div className="border-b border-line p-3"><Button className="w-full" icon={<Plus className="h-4 w-4" />} onClick={newSession}>New conversation</Button></div>
        <ul className="flex-1 overflow-y-auto p-2 scroll-thin">
          {(sessions.data ?? []).map((s) => (
            <li key={s.id} className={cx("group flex items-center justify-between rounded-md px-2 py-1.5 text-sm", s.id === sid ? "bg-navy-50 text-navy" : "text-ink-2 hover:bg-canvas")}>
              <button className="min-w-0 flex-1 truncate text-left" onClick={() => setSid(s.id)}>{s.title}<div className="text-[11px] text-faint">{when(s.created_at)}</div></button>
              <button className="invisible text-faint hover:text-bad group-hover:visible" onClick={() => remove(s.id)}><Trash2 className="h-3.5 w-3.5" /></button>
            </li>
          ))}
        </ul>
      </aside>
      <div className="flex min-w-0 flex-col overflow-hidden rounded-xl border border-line bg-surface">
        <div className="flex-1 space-y-5 overflow-y-auto px-6 py-5 scroll-thin">
          {messages.length === 0 && !busy && (
            <div className="mx-auto max-w-xl py-10 text-center">
              <Bot className="mx-auto h-8 w-8 text-teal" />
              <div className="mt-2 text-sm font-semibold">Ask anything about this dataset</div>
              <p className="mt-1 text-sm text-muted">Follow-up questions keep the context of the conversation.</p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                {(suggestions.data ?? []).map((s) => (
                  <button key={s} onClick={() => send(s)} className="rounded-full border border-line px-3 py-1.5 text-xs text-ink-2 hover:border-navy/40 hover:bg-navy-50">{s}</button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m) => m.role === "user" ? (
            <div key={m.id} className="flex justify-end gap-2">
              <div className="max-w-[75%] rounded-2xl rounded-tr-sm bg-navy px-4 py-2 text-sm text-white">{m.content}</div>
              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-canvas"><UserIcon className="h-4 w-4 text-muted" /></div>
            </div>
          ) : <AssistantMessage key={m.id} m={m} datasetId={datasetId} onFollow={send} />)}
          {busy && (
            <div className="flex gap-2">
              <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-teal-50"><Bot className="h-4 w-4 text-teal" /></div>
              <div className="rounded-2xl rounded-tl-sm border border-line px-4 py-2.5 text-sm text-muted">
                <span className="inline-flex gap-1"><Dot d={0} /><Dot d={150} /><Dot d={300} /></span> Planning, executing and validating…
              </div>
            </div>
          )}
          <ErrorBox error={err} />
          <div ref={endRef} />
        </div>
        <form onSubmit={(e) => { e.preventDefault(); send(input); }} className="flex items-end gap-2 border-t border-line p-3">
          <Textarea rows={1} value={input} onChange={(e) => setInput(e.target.value)} placeholder="e.g. Which product generated the highest revenue?"
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input); } }} className="max-h-40 min-h-9 resize-none" />
          <Button type="submit" variant="primary" loading={busy} disabled={!input.trim()} icon={<Send className="h-4 w-4" />}>Ask</Button>
        </form>
      </div>
    </div>
  );
}

function Dot({ d }: { d: number }) {
  return <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-teal" style={{ animationDelay: `${d}ms` }} />;
}

function AssistantMessage({ m, datasetId, onFollow }: { m: Msg; datasetId: number; onFollow: (q: string) => void }) {
  const p = m.payload ?? {};
  const [showCode, setShowCode] = useState(false);
  const [showLog, setShowLog] = useState(false);
  const [code, setCode] = useState<string>(p.code ?? "");
  const [rerun, setRerun] = useState<any>(null);
  const [running, setRunning] = useState(false);
  const toast = useToast();
  const result = rerun?.result ?? p.result;
  const figure = rerun?.figure ?? p.figure;

  async function run() {
    setRunning(true);
    try {
      const r = await api("/api/chat/execute", { body: { dataset_id: datasetId, language: p.language, code } });
      if (!r.status.ok) toast(r.status.error, "bad"); else setRerun(r);
    } catch (e) { toast((e as Error).message, "bad"); } finally { setRunning(false); }
  }
  return (
    <div className="flex gap-2">
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-teal-50"><Bot className="h-4 w-4 text-teal" /></div>
      <div className="min-w-0 flex-1 space-y-3">
        <div className="rounded-2xl rounded-tl-sm border border-line px-4 py-3">
          <Markdown text={m.content} />
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            {p.engine && <Badge>{p.engine}</Badge>}
            {p.language && <Badge tone="navy">{p.language === "tool" ? "validated analysis" : p.language}</Badge>}
            {p.validation && (p.validation.passed
              ? <Badge tone="ok"><ShieldCheck className="h-3 w-3" />{p.validation.numbers_cited ? `${p.validation.numbers_cited} figures verified` : "verified"}</Badge>
              : <Badge tone="warn"><ShieldAlert className="h-3 w-3" />unverified figures</Badge>)}
            {p.plan?.approach && <span className="text-xs text-muted">· {p.plan.approach}</span>}
          </div>
        </div>
        {figure && <div className="rounded-xl border border-line p-3"><Plot figure={figure} height={300} /></div>}
        {result?.kind === "table" && result.rows?.length > 0 && <DataTable columns={result.columns} rows={result.rows.slice(0, 100)} maxHeight={280} />}
        {result && result.kind !== "table" && (
          <div className="rounded-lg border border-line bg-canvas px-3 py-2 font-mono text-xs text-ink-2">
            {typeof result.value === "object" ? <KeyValue items={Object.entries(result.value).map(([k, v]) => [k, typeof v === "object" ? JSON.stringify(v) : String(v)])} /> : String(result.value)}
          </div>
        )}
        <div className="flex flex-wrap items-center gap-3 text-xs">
          {p.code && <button onClick={() => setShowCode(!showCode)} className="flex items-center gap-1 text-muted hover:text-navy">{showCode ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}<Code2 className="h-3.5 w-3.5" />Code</button>}
          {p.execution_log && <button onClick={() => setShowLog(!showLog)} className="flex items-center gap-1 text-muted hover:text-navy">{showLog ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}Execution log</button>}
        </div>
        {showCode && (
          <div className="overflow-hidden rounded-lg border border-line">
            <textarea value={code} onChange={(e) => setCode(e.target.value)} spellCheck={false} disabled={p.language === "tool"}
              className="block h-44 w-full resize-y bg-[#0f1b2d] p-3 font-mono text-xs leading-relaxed text-[#d6e2f0] focus:outline-none" />
            {p.language !== "tool" && (
              <div className="flex items-center justify-between border-t border-line bg-canvas px-3 py-1.5">
                <span className="text-[11px] text-muted">Runs read-only in the sandbox (no files, no network, time & memory limits).</span>
                <Button size="sm" icon={<Play className="h-3.5 w-3.5" />} loading={running} onClick={run}>Run edited code</Button>
              </div>
            )}
          </div>
        )}
        {showLog && (
          <ol className="space-y-1 rounded-lg border border-line bg-canvas p-3 text-xs text-ink-2">
            {p.execution_log.map((l: any, i: number) => (
              <li key={i}><span className="font-medium">{l.step}</span>{" "}
                {Object.entries(l).filter(([k]) => k !== "step").map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`).join(" · ")}</li>
            ))}
            {p.stdout && <li><span className="font-medium">stdout</span> <pre className="mt-1 whitespace-pre-wrap">{p.stdout}</pre></li>}
          </ol>
        )}
        {p.follow_ups?.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {p.follow_ups.map((f: string) => <button key={f} onClick={() => onFollow(f)} className="rounded-full border border-line px-2.5 py-1 text-xs text-ink-2 hover:border-navy/40 hover:bg-navy-50">{f}</button>)}
          </div>
        )}
      </div>
    </div>
  );
}
