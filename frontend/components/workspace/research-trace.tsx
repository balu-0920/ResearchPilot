import { Check, X } from "lucide-react";

import type { ResearchStats, TraceStep } from "@/types";

const LABEL: Record<string, string> = {
  query_analysis: "Understood the question",
  analyze_question: "Analyzed the question",
  clarification: "Asked for clarification",
  document_retrieval: "Searched your documents",
  document_search: "Searched project documents",
  web_research: "Searched the web",
  web_search: "Searched the web",
  web_fetch: "Read web pages",
  web_snippets: "Used search snippets",
  context_combiner: "Combined sources",
  evidence_evaluation: "Evaluated evidence",
  evidence_comparison: "Compared sources",
  additional_research: "Researched further",
  claim_verification: "Verified claims",
  research_limit_reached: "Stopped at the research limit",
  answer_generation: "Generated answer",
  citation_building: "Built citations",
  final_validation: "Verified sources",
};

/** One line per step. Agent steps bring their own one-sentence summary; older steps get a label plus their count. */
function describe(s: TraceStep): string {
  const key = String(s.action ?? s.step);
  if (s.summary) return s.summary;
  const label = LABEL[key] ?? key.replace(/_/g, " ");
  return s.detail ? `${label} · ${s.detail}` : label;
}

export function formatDuration(ms: number | null | undefined): string | null {
  if (ms == null) return null;
  return ms < 1000 ? `${Math.max(ms, 1)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/** "Sources used: 7 · Research steps: 5 · Time: 8.4 s" — counts and time only. */
export function StatsLine({ stats }: { stats: ResearchStats }) {
  const time = formatDuration(stats.duration_ms);
  const parts = [`Sources used: ${stats.sources_used}`, stats.steps > 0 ? `Research steps: ${stats.steps}` : null, time ? `Time: ${time}` : null].filter(Boolean);
  return (
    <p className="mt-2 text-xs text-muted" data-testid="research-stats">
      {parts.join(" · ")}
    </p>
  );
}

/** "Research Activity": the high-level actions the research took, plus counts and time. Never model reasoning. */
export function ResearchTrace({ steps, stats }: { steps: TraceStep[]; stats?: ResearchStats | null }) {
  if (steps.length === 0) return stats ? <div className="mt-3 border-t border-line pt-1"><StatsLine stats={stats} /></div> : null;
  return (
    <details className="mt-3 border-t border-line pt-2 text-xs text-muted" data-testid="research-trace">
      <summary className="cursor-pointer select-none font-medium">
        Research Activity ({steps.length})
        {stats && <span className="ml-2 font-normal">{[`${stats.sources_used} sources`, formatDuration(stats.duration_ms)].filter(Boolean).join(" · ")}</span>}
      </summary>
      <ol className="mt-1.5 space-y-1">
        {steps.map((s, i) => {
          const failed = s.status === "failed";
          return (
            <li key={i} className="flex items-start gap-1.5">
              {failed ? <X className="mt-0.5 size-3 shrink-0 text-danger" aria-label="failed" /> : <Check className="mt-0.5 size-3 shrink-0 text-accent" aria-label="done" />}
              <span>{describe(s)}</span>
            </li>
          );
        })}
      </ol>
      {stats && <StatsLine stats={stats} />}
    </details>
  );
}
