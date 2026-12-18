// Thin typed client for the FastAPI backend.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const TOKEN_KEY = "adip.token";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function getToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string | null) {
  if (token) window.localStorage.setItem(TOKEN_KEY, token);
  else window.localStorage.removeItem(TOKEN_KEY);
}

async function parseError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail))
      return body.detail.map((d: { loc?: string[]; msg: string }) => `${d.loc?.slice(-1)[0] ?? ""}: ${d.msg}`).join("; ");
    return JSON.stringify(body);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

type Method = "GET" | "POST" | "PUT" | "PATCH" | "DELETE";

export async function api<T = any>(path: string, opts: { method?: Method; body?: unknown; form?: FormData } = {}): Promise<T> {
  const headers: Record<string, string> = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let body: BodyInit | undefined;
  if (opts.form) body = opts.form;
  else if (opts.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.body);
  }
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { method: opts.method ?? (body ? "POST" : "GET"), headers, body });
  } catch {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is the backend running?`);
  }
  if (res.status === 401 && token) {
    setToken(null);
    if (typeof window !== "undefined" && !window.location.pathname.startsWith("/login")) window.location.href = "/login";
  }
  if (!res.ok) throw new ApiError(res.status, await parseError(res));
  if (res.status === 204) return undefined as T;
  return res.json();
}

export async function login(email: string, password: string) {
  const form = new URLSearchParams({ username: email, password });
  const res = await fetch(`${API_URL}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: form,
  }).catch(() => {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is the backend running?`);
  });
  if (!res.ok) throw new ApiError(res.status, await parseError(res));
  return res.json();
}

/** Download an authenticated file (exports, CSVs). */
export async function download(path: string, fallbackName: string, opts: { method?: Method; body?: unknown } = {}) {
  const headers: Record<string, string> = { Authorization: `Bearer ${getToken() ?? ""}` };
  if (opts.body) headers["Content-Type"] = "application/json";
  const res = await fetch(`${API_URL}${path}`, {
    method: opts.method ?? "GET",
    headers,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (!res.ok) throw new ApiError(res.status, await parseError(res));
  const blob = await res.blob();
  const cd = res.headers.get("Content-Disposition") ?? "";
  const m = /filename="?([^";]+)"?/.exec(cd);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = m?.[1] ?? fallbackName;
  a.click();
  URL.revokeObjectURL(a.href);
}

export interface Job {
  id: string;
  kind: string;
  status: "queued" | "running" | "succeeded" | "failed";
  progress: number;
  message: string;
  result: any;
  error: string | null;
}

/** Poll a background job until it finishes. */
export async function waitForJob(id: string, onProgress?: (j: Job) => void, signal?: AbortSignal): Promise<Job> {
  for (;;) {
    if (signal?.aborted) throw new ApiError(0, "Cancelled");
    const j = await api<Job>(`/api/jobs/${id}`);
    onProgress?.(j);
    if (j.status === "succeeded") return j;
    if (j.status === "failed") throw new ApiError(500, j.message || j.error || "Job failed");
    await new Promise((r) => setTimeout(r, 900));
  }
}

// ---- shared types
export interface Dataset {
  id: number;
  name: string;
  description: string;
  source_type: string;
  current_version: number;
  n_rows: number;
  n_cols: number;
  size_bytes: number;
  created_at: string;
  updated_at: string;
  pending_versions: number[];
  is_owner: boolean;
  shared_with: number[];
  source_detail: Record<string, any>;
}

export interface ColumnInfo {
  name: string;
  dtype: string;
  semantic_type: string;
  missing: number;
  missing_pct: number;
  unique: number;
  sample: unknown[];
  min?: unknown;
  max?: unknown;
  mean?: number;
}

export interface Table {
  columns: string[];
  rows: unknown[][];
  total_rows: number;
}

export interface ChartSpec {
  id: string;
  title: string;
  group?: string;
  figure: any;
}

export interface User {
  id: number;
  email: string;
  full_name: string;
  role: "admin" | "analyst" | "viewer";
}
