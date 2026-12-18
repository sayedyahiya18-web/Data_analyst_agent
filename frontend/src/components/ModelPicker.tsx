"use client";

import { api } from "@/lib/api";
import { useLoad } from "@/lib/hooks";
import { Select } from "./ui";

export interface ModelSummary {
  id: number; name: string; task: string; target: string | null; algorithm: string; version: number;
  metrics: Record<string, any>; dataset_id: number; dataset_version: number; features: string[]; status: string; created_at: string;
}

export function useModels(datasetId?: number | null, task?: string[]) {
  const r = useLoad<ModelSummary[]>(() => api(`/api/ml/models${datasetId ? `?dataset_id=${datasetId}` : ""}`), [datasetId]);
  const models = (r.data ?? []).filter((m) => !task || task.includes(m.task));
  return { ...r, models };
}

export function modelLabel(m: ModelSummary) {
  return `#${m.id} · ${m.name} · ${m.algorithm}`;
}

export function ModelSelect({ models, value, onChange }: { models: ModelSummary[]; value: number | null; onChange: (id: number) => void }) {
  return (
    <Select value={value ?? ""} onChange={(e) => onChange(Number(e.target.value))} placeholder={models.length ? "Choose a model" : "No models — train one in ML Studio"}
      options={models.map((m) => ({ value: m.id, label: modelLabel(m) }))} />
  );
}
