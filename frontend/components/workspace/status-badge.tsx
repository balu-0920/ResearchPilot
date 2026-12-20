import { AlertCircle, CheckCircle2, Loader2 } from "lucide-react";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";
import type { DocumentStatus } from "@/types";

export function StatusBadge({ status }: { status: DocumentStatus }) {
  const map: Record<DocumentStatus, { label: string; icon: ReactNode; cls: string }> = {
    UPLOADED: { label: "Uploaded", icon: <Loader2 className="size-3 animate-spin" aria-hidden />, cls: "bg-paper text-muted" },
    PROCESSING: { label: "Processing", icon: <Loader2 className="size-3 animate-spin" aria-hidden />, cls: "bg-paper text-muted" },
    READY: { label: "Ready", icon: <CheckCircle2 className="size-3" aria-hidden />, cls: "bg-accent-soft text-accent" },
    FAILED: { label: "Failed", icon: <AlertCircle className="size-3" aria-hidden />, cls: "bg-danger-soft text-danger" },
  };
  const { label, icon, cls } = map[status];
  return (
    <span className={cn("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium", cls)}>
      {icon}
      {label}
    </span>
  );
}
