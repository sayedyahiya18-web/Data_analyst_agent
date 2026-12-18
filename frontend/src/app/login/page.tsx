"use client";

import { FlaskConical } from "lucide-react";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { Alert, Button, Field, Input } from "@/components/ui";
import { api, login } from "@/lib/api";
import { useApp } from "@/lib/store";

export default function LoginPage() {
  const { signIn } = useApp();
  const router = useRouter();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const r = mode === "login"
        ? await login(email, password)
        : await api("/api/auth/register", { body: { email, password, full_name: name } });
      signIn(r.access_token, r.user);
      router.replace("/");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-screen">
      <div className="hidden w-[44%] flex-col justify-between bg-navy p-12 text-white lg:flex">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-md bg-white/10"><FlaskConical className="h-4 w-4" /></div>
          <span className="font-semibold">Data Intelligence Platform</span>
        </div>
        <div className="max-w-md">
          <h1 className="text-3xl font-semibold leading-tight tracking-tight">An analyst, statistician and ML engineer — working on your data.</h1>
          <p className="mt-4 text-sm leading-relaxed text-white/70">
            Upload a dataset or connect a database, describe your objective, and the platform plans, executes,
            validates and explains the complete analysis. Every number comes from executed code.
          </p>
        </div>
        <div className="text-xs text-white/50">EDA · Statistics · AutoML · Forecasting · Explainable AI · Reporting</div>
      </div>
      <div className="flex flex-1 items-center justify-center p-6">
        <form onSubmit={submit} className="w-full max-w-sm space-y-4">
          <div>
            <h2 className="text-xl font-semibold tracking-tight">{mode === "login" ? "Sign in" : "Create your account"}</h2>
            <p className="mt-1 text-sm text-muted">
              {mode === "login" ? "Welcome back." : "The first account created becomes the administrator."}
            </p>
          </div>
          {error && <Alert tone="bad">{error}</Alert>}
          {mode === "register" && (
            <Field label="Full name"><Input value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" /></Field>
          )}
          <Field label="Email"><Input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" /></Field>
          <Field label="Password" hint={mode === "register" ? "At least 8 characters" : undefined}>
            <Input type="password" required minLength={mode === "register" ? 8 : 1} value={password}
              onChange={(e) => setPassword(e.target.value)} autoComplete={mode === "login" ? "current-password" : "new-password"} />
          </Field>
          <Button type="submit" variant="primary" className="w-full" loading={busy}>
            {mode === "login" ? "Sign in" : "Create account"}
          </Button>
          <p className="text-center text-sm text-muted">
            {mode === "login" ? "No account yet? " : "Already registered? "}
            <button type="button" className="font-medium text-navy hover:underline"
              onClick={() => { setMode(mode === "login" ? "register" : "login"); setError(null); }}>
              {mode === "login" ? "Create one" : "Sign in"}
            </button>
          </p>
        </form>
      </div>
    </div>
  );
}
