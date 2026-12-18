"use client";

import { Database } from "lucide-react";
import Link from "next/link";
import { useApp } from "@/lib/store";
import { Button, Empty } from "./ui";

/** Renders children only when a dataset is selected; otherwise a helpful empty state. */
export function NeedDataset({ children }: { children: (id: number) => React.ReactNode }) {
  const { datasetId } = useApp();
  if (!datasetId)
    return (
      <Empty icon={<Database className="h-8 w-8" />} title="No dataset selected"
        action={<Link href="/workspace"><Button variant="primary">Go to Data Workspace</Button></Link>}>
        Upload a file, connect a database or load a sample dataset to get started.
      </Empty>
    );
  return <>{children(datasetId)}</>;
}
