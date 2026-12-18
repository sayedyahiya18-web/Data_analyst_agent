"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ColumnInfo, Job, waitForJob } from "./api";

/**
 * Load data with loading/error state and a reload function.
 * `deps` are compared by value (serialised), so callers can pass ids and filters directly.
 */
export function useLoad<T>(fn: (() => Promise<T>) | null, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(false);
  const [tick, setTick] = useState(0);
  const fnRef = useRef(fn);
  useEffect(() => {
    fnRef.current = fn;
  });
  const key = JSON.stringify(deps);
  useEffect(() => {
    let alive = true;
    const f = fnRef.current;
    Promise.resolve()
      .then(() => {
        if (!alive) return undefined;
        if (!f) {
          setData(null);
          return undefined;
        }
        setLoading(true);
        setError(null);
        return f().then((d) => alive && setData(d));
      })
      .catch((e) => alive && setError(e))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [key, tick]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading, reload, setData };
}

export interface Schema {
  version: number;
  n_rows: number;
  n_cols: number;
  columns: ColumnInfo[];
  memory_mb: number;
}

export function useSchema(datasetId: number | null) {
  const r = useLoad<Schema>(datasetId ? () => api(`/api/datasets/${datasetId}/schema`) : null, [datasetId]);
  const cols = r.data?.columns ?? [];
  const by = (types: string[]) => cols.filter((c) => types.includes(c.semantic_type)).map((c) => c.name);
  return {
    ...r,
    columns: cols.map((c) => c.name),
    numeric: by(["numeric"]),
    numericAll: by(["numeric", "binary"]),
    categorical: by(["categorical", "binary", "boolean"]),
    datetime: by(["datetime"]),
  };
}

/** Run a background job with progress reporting. */
export function useJob() {
  const [job, setJob] = useState<Job | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const start = useCallback(async (submit: () => Promise<{ job_id: string }>) => {
    setRunning(true);
    setError(null);
    setJob(null);
    try {
      const { job_id } = await submit();
      const done = await waitForJob(job_id, setJob);
      setJob(done);
      return done;
    } catch (e) {
      setError(e);
      return null;
    } finally {
      setRunning(false);
    }
  }, []);
  return { job, running, error, start };
}
