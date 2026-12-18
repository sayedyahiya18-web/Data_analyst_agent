"use client";

import {
  Activity, BarChart3, Bot, BrainCircuit, Database, FileText, FlaskConical, GitCompare, History, LayoutDashboard,
  Lightbulb, LineChart, LogOut, MessagesSquare, Plug, ScanSearch, Settings, Sigma, Sparkles, Table2, Wand2,
} from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect } from "react";
import { useApp } from "@/lib/store";
import { bytes, num } from "@/lib/format";
import { cx, Spinner } from "./ui";

const NAV: { group: string; items: { href: string; label: string; icon: React.ElementType }[] }[] = [
  { group: "", items: [
    { href: "/", label: "Overview", icon: LayoutDashboard },
    { href: "/autonomous", label: "Autonomous Analyst", icon: Sparkles },
  ] },
  { group: "Data", items: [
    { href: "/workspace", label: "Data Workspace", icon: Database },
    { href: "/explorer", label: "Dataset Explorer", icon: Table2 },
    { href: "/cleaning", label: "Cleaning Studio", icon: Wand2 },
    { href: "/connections", label: "Connections", icon: Plug },
  ] },
  { group: "Analysis", items: [
    { href: "/eda", label: "Exploratory Analysis", icon: BarChart3 },
    { href: "/statistics", label: "Statistical Analysis", icon: Sigma },
    { href: "/chat", label: "AI Data Analyst", icon: MessagesSquare },
    { href: "/insights", label: "Insights", icon: Lightbulb },
  ] },
  { group: "Modeling", items: [
    { href: "/ml", label: "ML Studio", icon: BrainCircuit },
    { href: "/predict", label: "Prediction & Forecast", icon: LineChart },
    { href: "/explain", label: "Explainable AI", icon: ScanSearch },
    { href: "/whatif", label: "What-If Simulator", icon: GitCompare },
    { href: "/monitoring", label: "Model Monitoring", icon: Activity },
  ] },
  { group: "Output", items: [
    { href: "/reports", label: "Reports", icon: FileText },
    { href: "/history", label: "Analysis History", icon: History },
    { href: "/settings", label: "Settings", icon: Settings },
  ] },
];

export function Shell({ children }: { children: React.ReactNode }) {
  const { ready, user } = useApp();
  const path = usePathname();
  const router = useRouter();
  const isLogin = path === "/login";

  useEffect(() => {
    if (ready && !user && !isLogin) router.replace("/login");
  }, [ready, user, isLogin, router]);

  if (isLogin) return <>{children}</>;
  if (!ready || !user)
    return <div className="flex min-h-screen items-center justify-center"><Spinner label="Loading workspace…" /></div>;

  return (
    <div className="flex min-h-screen">
      <Sidebar path={path} />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main className="mx-auto w-full max-w-[1400px] flex-1 px-8 py-7">{children}</main>
      </div>
    </div>
  );
}

function Sidebar({ path }: { path: string }) {
  return (
    <aside className="sticky top-0 hidden h-screen w-[232px] shrink-0 flex-col border-r border-line bg-surface lg:flex">
      <div className="flex h-14 items-center gap-2.5 border-b border-line px-5">
        <div className="flex h-7 w-7 items-center justify-center rounded-md bg-navy text-white"><FlaskConical className="h-4 w-4" /></div>
        <div className="leading-tight">
          <div className="text-[13px] font-semibold text-ink">Data Intelligence</div>
          <div className="text-[11px] text-muted">Autonomous analytics</div>
        </div>
      </div>
      <nav className="flex-1 overflow-y-auto px-3 py-3 scroll-thin">
        {NAV.map((g) => (
          <div key={g.group || "main"} className="mb-3">
            {g.group && <div className="px-2 pb-1 pt-2 text-[10.5px] font-semibold uppercase tracking-wider text-faint">{g.group}</div>}
            {g.items.map(({ href, label, icon: Icon }) => {
              const active = href === "/" ? path === "/" : path.startsWith(href);
              return (
                <Link key={href} href={href}
                  className={cx("flex items-center gap-2.5 rounded-md px-2 py-1.5 text-[13px] transition-colors",
                    active ? "bg-navy-50 font-medium text-navy" : "text-ink-2 hover:bg-canvas")}>
                  <Icon className={cx("h-4 w-4", active ? "text-navy" : "text-faint")} />
                  {label}
                </Link>
              );
            })}
          </div>
        ))}
      </nav>
    </aside>
  );
}

function TopBar() {
  const { user, datasets, datasetId, setDatasetId, dataset, signOut } = useApp();
  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-4 border-b border-line bg-surface/90 px-8 backdrop-blur">
      <div className="flex min-w-0 items-center gap-3">
        <Database className="h-4 w-4 shrink-0 text-faint" />
        {datasets.length ? (
          <select value={datasetId ?? ""} onChange={(e) => setDatasetId(Number(e.target.value))}
            className="h-8 max-w-[320px] truncate rounded-md border border-line bg-surface px-2 text-sm font-medium text-ink focus:outline-none focus:ring-2 focus:ring-navy/15">
            {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
        ) : (
          <Link href="/workspace" className="text-sm text-navy hover:underline">Add a dataset to begin</Link>
        )}
        {dataset && (
          <span className="hidden truncate text-xs text-muted md:inline">
            v{dataset.current_version} · {num(dataset.n_rows)} rows · {dataset.n_cols} cols · {bytes(dataset.size_bytes)}
            {dataset.pending_versions.length > 0 && <Link href="/cleaning" className="ml-2 text-warn">· {dataset.pending_versions.length} version pending approval</Link>}
          </span>
        )}
      </div>
      <div className="flex items-center gap-3">
        <Link href="/chat" className="hidden items-center gap-1.5 rounded-md border border-line px-2.5 py-1 text-xs text-ink-2 hover:bg-canvas sm:flex">
          <Bot className="h-3.5 w-3.5 text-teal" /> Ask the analyst
        </Link>
        <div className="text-right leading-tight">
          <div className="text-xs font-medium text-ink">{user?.full_name || user?.email}</div>
          <div className="text-[11px] capitalize text-muted">{user?.role}</div>
        </div>
        <button onClick={signOut} title="Sign out" className="rounded-md p-1.5 text-muted hover:bg-canvas hover:text-ink">
          <LogOut className="h-4 w-4" />
        </button>
      </div>
    </header>
  );
}
