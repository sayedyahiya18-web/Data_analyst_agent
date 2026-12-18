"use client";

import clsx from "clsx";
import { AlertTriangle, CheckCircle2, Info, Loader2, X, XCircle } from "lucide-react";
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { cell } from "@/lib/format";

export const cx = clsx;

// ---------------------------------------------------------------- layout

export function PageHeader({ title, description, actions }: { title: string; description?: string; actions?: React.ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-[22px] font-semibold tracking-tight text-ink">{title}</h1>
        {description && <p className="mt-1 max-w-3xl text-sm text-muted">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Card({ title, subtitle, actions, children, className, pad = true }: {
  title?: React.ReactNode; subtitle?: React.ReactNode; actions?: React.ReactNode; children?: React.ReactNode;
  className?: string; pad?: boolean;
}) {
  return (
    <section className={cx("animate-in rounded-xl border border-line bg-surface shadow-[0_1px_2px_rgba(16,24,40,0.04)]", className)}>
      {(title || actions) && (
        <header className="flex items-start justify-between gap-3 border-b border-line px-5 py-3.5">
          <div className="min-w-0">
            {title && <h2 className="text-sm font-semibold text-ink">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-muted">{subtitle}</p>}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={pad ? "p-5" : ""}>{children}</div>
    </section>
  );
}

export function Stat({ label, value, hint, tone }: { label: string; value: React.ReactNode; hint?: React.ReactNode; tone?: "ok" | "warn" | "bad" }) {
  return (
    <div className="rounded-xl border border-line bg-surface px-4 py-3.5">
      <div className="text-xs font-medium text-muted">{label}</div>
      <div className={cx("mt-1 text-[22px] font-semibold tabular-nums tracking-tight",
        tone === "ok" ? "text-ok" : tone === "warn" ? "text-warn" : tone === "bad" ? "text-bad" : "text-ink")}>{value}</div>
      {hint && <div className="mt-0.5 text-xs text-faint">{hint}</div>}
    </div>
  );
}

// ---------------------------------------------------------------- controls

type BtnVariant = "primary" | "secondary" | "ghost" | "danger" | "accent";

export function Button({ variant = "secondary", loading, icon, children, className, size = "md", ...rest }:
  React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: BtnVariant; loading?: boolean; icon?: React.ReactNode; size?: "sm" | "md" }) {
  return (
    <button
      {...rest}
      disabled={rest.disabled || loading}
      className={cx(
        "inline-flex items-center justify-center gap-1.5 rounded-lg font-medium transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-50",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-navy/30",
        size === "sm" ? "h-8 px-2.5 text-xs" : "h-9 px-3.5 text-sm",
        variant === "primary" && "bg-navy text-white hover:bg-navy-600",
        variant === "accent" && "bg-teal text-white hover:opacity-90",
        variant === "secondary" && "border border-line-strong bg-surface text-ink-2 hover:bg-canvas",
        variant === "ghost" && "text-ink-2 hover:bg-canvas",
        variant === "danger" && "border border-bad/30 bg-surface text-bad hover:bg-bad-50",
        className,
      )}
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : icon}
      {children}
    </button>
  );
}

const inputCls =
  "h-9 w-full rounded-lg border border-line-strong bg-surface px-3 text-sm text-ink placeholder:text-faint focus:border-navy focus:outline-none focus:ring-2 focus:ring-navy/15 disabled:bg-canvas";

export function Input(props: React.InputHTMLAttributes<HTMLInputElement>) {
  return <input {...props} className={cx(inputCls, props.className)} />;
}

export function Textarea(props: React.TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea {...props} className={cx(inputCls, "h-auto py-2", props.className)} />;
}

export function Select({ options, placeholder, className, ...rest }: React.SelectHTMLAttributes<HTMLSelectElement> & {
  options: (string | { value: string | number; label: string })[]; placeholder?: string;
}) {
  return (
    <select {...rest} className={cx(inputCls, "pr-8", className)}>
      {placeholder !== undefined && <option value="">{placeholder}</option>}
      {options.map((o) => typeof o === "string"
        ? <option key={o} value={o}>{o}</option>
        : <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  );
}

export function Field({ label, hint, children, className }: { label: string; hint?: string; children: React.ReactNode; className?: string }) {
  return (
    <label className={cx("block", className)}>
      <span className="mb-1 block text-xs font-medium text-ink-2">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-faint">{hint}</span>}
    </label>
  );
}

export function MultiSelect({ options, value, onChange, max = 999 }: { options: string[]; value: string[]; onChange: (v: string[]) => void; max?: number }) {
  return (
    <div className="flex max-h-44 flex-wrap gap-1.5 overflow-auto rounded-lg border border-line-strong p-2 scroll-thin">
      {options.map((o) => {
        const on = value.includes(o);
        return (
          <button type="button" key={o}
            onClick={() => onChange(on ? value.filter((v) => v !== o) : value.length < max ? [...value, o] : value)}
            className={cx("rounded-md border px-2 py-0.5 text-xs transition-colors",
              on ? "border-navy bg-navy-50 text-navy" : "border-line text-ink-2 hover:bg-canvas")}>
            {o}
          </button>
        );
      })}
      {!options.length && <span className="text-xs text-faint">No columns available</span>}
    </div>
  );
}

export function Tabs<T extends string>({ tabs, value, onChange }: { tabs: { id: T; label: string; count?: number }[]; value: T; onChange: (t: T) => void }) {
  return (
    <div className="mb-4 flex gap-1 border-b border-line">
      {tabs.map((t) => (
        <button key={t.id} onClick={() => onChange(t.id)}
          className={cx("-mb-px border-b-2 px-3 pb-2 pt-1 text-sm font-medium transition-colors",
            value === t.id ? "border-navy text-navy" : "border-transparent text-muted hover:text-ink-2")}>
          {t.label}
          {t.count !== undefined && <span className="ml-1.5 rounded bg-canvas px-1.5 text-xs text-muted">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

// ---------------------------------------------------------------- feedback

export function Badge({ tone = "neutral", children }: { tone?: "neutral" | "navy" | "teal" | "ok" | "warn" | "bad"; children: React.ReactNode }) {
  return (
    <span className={cx("inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium",
      tone === "neutral" && "bg-canvas text-ink-2 ring-1 ring-line",
      tone === "navy" && "bg-navy-50 text-navy",
      tone === "teal" && "bg-teal-50 text-teal",
      tone === "ok" && "bg-ok-50 text-ok",
      tone === "warn" && "bg-warn-50 text-warn",
      tone === "bad" && "bg-bad-50 text-bad")}>
      {children}
    </span>
  );
}

export function severityTone(s: string): "bad" | "warn" | "neutral" | "ok" {
  return s === "high" || s === "alert" || s === "error" ? "bad" : s === "medium" || s === "warning" ? "warn" : s === "ok" ? "ok" : "neutral";
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 py-6 text-sm text-muted">
      <Loader2 className="h-4 w-4 animate-spin text-navy" /> {label ?? "Loading…"}
    </div>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx("animate-pulse rounded-lg bg-line/60", className)} />;
}

export function Empty({ icon, title, children, action }: { icon?: React.ReactNode; title: string; children?: React.ReactNode; action?: React.ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-line-strong bg-surface px-6 py-12 text-center">
      {icon && <div className="mb-3 text-faint">{icon}</div>}
      <div className="text-sm font-semibold text-ink">{title}</div>
      {children && <div className="mt-1 max-w-md text-sm text-muted">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function Alert({ tone = "info", title, children }: { tone?: "info" | "ok" | "warn" | "bad"; title?: string; children?: React.ReactNode }) {
  const Icon = tone === "ok" ? CheckCircle2 : tone === "warn" ? AlertTriangle : tone === "bad" ? XCircle : Info;
  return (
    <div className={cx("flex gap-2.5 rounded-lg border px-3.5 py-2.5 text-sm",
      tone === "info" && "border-navy/15 bg-navy-50 text-navy",
      tone === "ok" && "border-ok/20 bg-ok-50 text-ok",
      tone === "warn" && "border-warn/25 bg-warn-50 text-warn",
      tone === "bad" && "border-bad/20 bg-bad-50 text-bad")}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="min-w-0">
        {title && <div className="font-medium">{title}</div>}
        {children && <div className={cx(title && "mt-0.5", "text-ink-2")}>{children}</div>}
      </div>
    </div>
  );
}

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  const msg = error instanceof Error ? error.message : String(error);
  return <Alert tone="bad" title="Something went wrong">{msg}</Alert>;
}

export function Progress({ value, label }: { value: number; label?: string }) {
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs text-muted">
        <span className="truncate">{label}</span>
        <span className="tabular-nums">{Math.round(value * 100)}%</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-line">
        <div className="h-full rounded-full bg-teal transition-all duration-500" style={{ width: `${Math.max(3, value * 100)}%` }} />
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- table

export function DataTable({ columns, rows, maxHeight = 420, onSort, sort, numberAlign = true, className }: {
  columns: string[]; rows: unknown[][]; maxHeight?: number; onSort?: (c: string) => void;
  sort?: { col: string; desc: boolean } | null; numberAlign?: boolean; className?: string;
}) {
  if (!columns.length) return <div className="py-6 text-center text-sm text-faint">No data</div>;
  return (
    <div className={cx("overflow-auto rounded-lg border border-line scroll-thin", className)} style={{ maxHeight }}>
      <table className="min-w-full border-collapse text-[13px]">
        <thead className="sticky top-0 z-10 bg-canvas">
          <tr>
            {columns.map((c) => (
              <th key={c} onClick={() => onSort?.(c)}
                className={cx("whitespace-nowrap border-b border-line px-3 py-2 text-left text-xs font-semibold text-ink-2",
                  onSort && "cursor-pointer select-none hover:text-navy")}>
                {c}{sort?.col === c && <span className="ml-1 text-navy">{sort.desc ? "↓" : "↑"}</span>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="odd:bg-surface even:bg-[#fbfcfd] hover:bg-navy-50/50">
              {r.map((v, j) => (
                <td key={j} className={cx("max-w-[320px] truncate whitespace-nowrap border-b border-line/70 px-3 py-1.5 text-ink-2",
                  numberAlign && typeof v === "number" && "text-right tabular-nums",
                  (v === null || v === undefined) && "text-faint")} title={cell(v)}>
                  {v === null || v === undefined ? "null" : cell(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ---------------------------------------------------------------- modal & toast

export function Modal({ open, onClose, title, children, footer, wide }: { open: boolean; onClose: () => void; title: string; children: React.ReactNode; footer?: React.ReactNode; wide?: boolean }) {
  useEffect(() => {
    const h = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    if (open) window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink/30 p-4 backdrop-blur-[1px]" onClick={onClose}>
      <div className={cx("animate-in max-h-[90vh] w-full overflow-auto rounded-xl bg-surface shadow-xl", wide ? "max-w-3xl" : "max-w-lg")} onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
          <h3 className="text-sm font-semibold">{title}</h3>
          <button onClick={onClose} className="rounded p-1 text-muted hover:bg-canvas"><X className="h-4 w-4" /></button>
        </div>
        <div className="p-5">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-line px-5 py-3">{footer}</div>}
      </div>
    </div>
  );
}

type Toast = { id: number; tone: "ok" | "bad" | "info"; text: string };
const ToastCtx = createContext<(text: string, tone?: Toast["tone"]) => void>(() => undefined);

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const push = useCallback((text: string, tone: Toast["tone"] = "ok") => {
    const id = Date.now() + Math.random();
    setToasts((t) => [...t, { id, tone, text }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 4500);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="fixed bottom-5 right-5 z-[60] flex w-80 flex-col gap-2">
        {toasts.map((t) => (
          <div key={t.id} className={cx("animate-in flex items-start gap-2 rounded-lg border bg-surface px-3.5 py-2.5 text-sm shadow-lg",
            t.tone === "ok" ? "border-ok/30" : t.tone === "bad" ? "border-bad/30" : "border-navy/20")}>
            {t.tone === "ok" ? <CheckCircle2 className="mt-0.5 h-4 w-4 text-ok" /> : t.tone === "bad" ? <XCircle className="mt-0.5 h-4 w-4 text-bad" /> : <Info className="mt-0.5 h-4 w-4 text-navy" />}
            <span className="text-ink-2">{t.text}</span>
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}

export const useToast = () => useContext(ToastCtx);

/** Minimal markdown: **bold**, paragraphs, > quotes. Content is escaped by React. */
export function Markdown({ text }: { text: string }) {
  const blocks = text.split(/\n{2,}/);
  return (
    <div className="prose-answer text-sm leading-relaxed text-ink-2">
      {blocks.map((b, i) => {
        const quote = b.startsWith(">");
        const content = quote ? b.replace(/^>\s?/gm, "") : b;
        const parts = content.split(/(\*\*[^*]+\*\*)/g).map((p, j) =>
          p.startsWith("**") && p.endsWith("**") ? <strong key={j}>{p.slice(2, -2)}</strong> : <span key={j}>{p}</span>);
        return quote ? <blockquote key={i}>{parts}</blockquote> : <p key={i}>{parts}</p>;
      })}
    </div>
  );
}

export function KeyValue({ items }: { items: [string, React.ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm">
      {items.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-muted">{k}</dt>
          <dd className="text-ink tabular-nums">{v}</dd>
        </div>
      ))}
    </dl>
  );
}
