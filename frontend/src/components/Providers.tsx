"use client";

import { AppProvider } from "@/lib/store";
import { Shell } from "./Shell";
import { ToastProvider } from "./ui";

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <AppProvider>
      <ToastProvider>
        <Shell>{children}</Shell>
      </ToastProvider>
    </AppProvider>
  );
}
