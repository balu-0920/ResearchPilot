"use client";

import { RefreshCw } from "lucide-react";

import { formatDuration } from "@/components/workspace/research-trace";
import { Skeleton } from "@/components/ui/skeleton";
import { useFetch } from "@/hooks/use-fetch";
import { api } from "@/lib/api";

function Row({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1">
      <dt className="text-muted">{label}</dt>
      <dd className="font-medium tabular-nums">{value}</dd>
    </div>
  );
}

const pct = (v: number | null) => (v == null ? "—" : `${Math.round(v * 100)}%`);
const dash = (v: number | null, digits = 1) => (v == null ? "—" : v.toFixed(digits));

/** Lightweight statistics for one project: counts and averages, no charts. Reloads after every answer. */
export function ProjectAnalyticsView({ projectId, refreshKey }: { projectId: string; refreshKey: number }) {
  const { data, loading, error, reload } = useFetch(() => api.projectAnalytics(projectId), `${projectId}:${refreshKey}`);

  if (loading && !data) return <Skeleton className="h-28 w-full" />;
  if (error && !data) {
    return (
      <p className="text-sm text-muted" role="status">
        Statistics aren&apos;t available right now.{" "}
        <button type="button" className="underline" onClick={() => void reload()}>
          Retry
        </button>
      </p>
    );
  }
  if (!data) return null;
  const runs = data.research_runs;
  const usage = data.source_usage;
  const used = usage.document_sources + usage.web_sources;
  return (
    <div data-testid="project-analytics" className="text-sm">
      {runs.total === 0 ? (
        <p className="rounded-lg border border-dashed border-line bg-paper/60 px-3 py-3 text-muted">No research yet. Ask a question and its statistics appear here.</p>
      ) : null}
      <dl className="divide-y divide-line">
        <Row label="Documents" value={`${data.documents_ready} ready of ${data.documents}`} />
        <Row label="Research sessions" value={data.sessions} />
        <Row label="Research queries" value={runs.total} />
        <Row label="Successful / failed" value={`${runs.completed} / ${runs.failed}${runs.success_rate != null ? ` (${pct(runs.success_rate)})` : ""}`} />
        <Row label="Average duration" value={formatDuration(data.avg_duration_ms == null ? null : Math.round(data.avg_duration_ms)) ?? "—"} />
        <Row label="Average sources per query" value={dash(data.avg_sources_per_query)} />
        <Row label="Document vs web sources" value={used === 0 ? "—" : `${usage.document_sources} / ${usage.web_sources}`} />
      </dl>
      <button type="button" onClick={() => void reload()} className="mt-2 inline-flex items-center gap-1 text-xs text-muted hover:text-ink">
        <RefreshCw className="size-3" aria-hidden /> Refresh
      </button>
    </div>
  );
}
