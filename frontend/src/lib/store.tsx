"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { api, Dataset, getToken, setToken, User } from "./api";

interface AppState {
  ready: boolean;
  user: User | null;
  datasets: Dataset[];
  datasetId: number | null;
  dataset: Dataset | null;
  setDatasetId: (id: number | null) => void;
  refreshDatasets: () => Promise<Dataset[]>;
  signIn: (token: string, user: User) => void;
  signOut: () => void;
}

const Ctx = createContext<AppState | null>(null);
const DS_KEY = "adip.dataset";

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [ready, setReady] = useState(false);
  const [user, setUser] = useState<User | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDsId] = useState<number | null>(null);

  const refreshDatasets = useCallback(async () => {
    const list = await api<Dataset[]>("/api/datasets");
    setDatasets(list);
    setDsId((cur) => (cur && list.some((d) => d.id === cur) ? cur : list[0]?.id ?? null));
    return list;
  }, []);

  useEffect(() => {
    const saved = window.localStorage.getItem(DS_KEY);
    if (saved) setDsId(Number(saved));
    if (!getToken()) {
      setReady(true);
      return;
    }
    api<User>("/api/auth/me")
      .then(async (u) => {
        setUser(u);
        await refreshDatasets().catch(() => undefined);
      })
      .catch(() => setToken(null))
      .finally(() => setReady(true));
  }, [refreshDatasets]);

  const setDatasetId = useCallback((id: number | null) => {
    setDsId(id);
    if (id) window.localStorage.setItem(DS_KEY, String(id));
    else window.localStorage.removeItem(DS_KEY);
  }, []);

  const signIn = useCallback(
    (token: string, u: User) => {
      setToken(token);
      setUser(u);
      refreshDatasets().catch(() => undefined);
    },
    [refreshDatasets],
  );

  const signOut = useCallback(() => {
    setToken(null);
    setUser(null);
    setDatasets([]);
    window.location.href = "/login";
  }, []);

  const dataset = useMemo(() => datasets.find((d) => d.id === datasetId) ?? null, [datasets, datasetId]);

  const value = useMemo(
    () => ({ ready, user, datasets, datasetId, dataset, setDatasetId, refreshDatasets, signIn, signOut }),
    [ready, user, datasets, datasetId, dataset, setDatasetId, refreshDatasets, signIn, signOut],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useApp() {
  const c = useContext(Ctx);
  if (!c) throw new Error("useApp must be used inside AppProvider");
  return c;
}
