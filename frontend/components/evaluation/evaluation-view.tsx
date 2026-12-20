"use client";

import { FlaskConical } from "lucide-react";
import type { ReactNode } from "react";

import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { useFetch } from "@/hooks/use-fetch";
import { api } from "@/lib/api";
import { formatDate } from "@/lib/utils";
import type { EvaluationReport, MetricValue, RetrievalEvaluation } from "@/types";

const pct = (m?: MetricValue) => (!m || m.mean == null ? "n/a" : `${(m.mean * 100).toFixed(1)}%`);
const num = (m?: MetricValue) => (!m || m.mean == null ? "n/a" : m.mean.toFixed(2));

function Card({ title, children, testid }: { title: string; children: ReactNode; testid: string }) {
  return (
    <section data-testid={testid} className="rounded-xl border border-line bg-surface p-6">
      <h2 className="font-serif text-xl font-medium">{title}</h2>
      <dl className="mt-4 divide-y divide-line text-sm">{children}</dl>
    </section>
  );
}

function Row({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-2">
      <dt>
        {label}
        {hint && <span className="block text-xs text-muted">{hint}</span>}
      </dt>
      <dd className="font-medium tabular-nums">{value}</dd>
    </div>
  );
}

function RagCard({ rag }: { rag: NonNullable<EvaluationReport["rag"]> }) {
  const m = rag.metrics;
  return (
    <Card title="RAG evaluation" testid="eval-rag">
      <Row label="Questions" value={`${rag.questions}`} hint={`${rag.answerable} answerable, ${rag.unanswerable} not in the corpus`} />
      <Row label={`Retrieval precision @${rag.top_k}`} value={pct(m.retrieval_precision)} hint="retrieved chunks from an expected source" />
      <Row label="Recall@K (sources)" value={pct(m.source_recall)} />
      <Row label="Context relevance" value={pct(m.context_relevance)} hint="retrieved chunks that contain an expected answer point" />
      <Row label="Recall@K (answer points)" value={pct(m.context_recall)} />
      <Row label="Answer relevance" value={pct(m.answer_relevance)} />
      <Row label="Answer correctness" value={pct(m.answer_correctness)} hint="expected answer points the answer covers" />
      <Row label="Faithfulness" value={pct(m.faithfulness)} hint="answer sentences supported by the retrieved text" />
      <Row label="Citation accuracy" value={pct(m.citation_accuracy)} hint="citations whose sentence the cited source supports" />
      <Row label="Citation completeness" value={pct(m.citation_completeness)} />
      <Row label="Abstention accuracy" value={pct(m.abstention_accuracy)} hint="unanswerable questions correctly not answered" />
    </Card>
  );
}

function AgentCard({ agent }: { agent: NonNullable<EvaluationReport["agent"]> }) {
  if (agent.skipped || !agent.metrics) {
    return (
      <Card title="Agent evaluation" testid="eval-agent">
        <Row label="Skipped" value={agent.skipped ?? "no data"} />
      </Card>
    );
  }
  const m = agent.metrics;
  return (
    <Card title="Agent evaluation" testid="eval-agent">
      <Row label="Cases" value={`${agent.cases ?? 0}`} />
      <Row label="Tool selection accuracy" value={pct(m.tool_selection_accuracy)} hint="expected tools used, forbidden tools not used" />
      <Row label="Completion rate" value={pct(m.completion_rate)} />
      <Row label="Verification success" value={pct(m.verification_success)} hint="cases that required verification" />
      <Row label="Average tool calls" value={num(m.avg_tool_calls)} />
      <Row label="Average iterations" value={num(m.avg_iterations)} />
      <Row label="Average unnecessary tool calls" value={num(m.avg_unnecessary_tool_calls)} />
      <Row label="Source quality" value={pct(m.source_quality)} />
      <Row label="Answer quality" value={pct(m.answer_quality)} hint="expected answer points the answer covers" />
    </Card>
  );
}

const f3 = (v?: number | null) => (v == null ? "n/a" : v.toFixed(3));
const ms = (v?: number | null) => (v == null ? "n/a" : v.toFixed(1));

function RetrievalCard({ retrieval }: { retrieval: RetrievalEvaluation }) {
  const k = retrieval.k;
  return (
    <section data-testid="eval-retrieval" className="mt-6 rounded-xl border border-line bg-surface p-6">
      <h2 className="font-serif text-xl font-medium">Retrieval evaluation</h2>
      <p className="mt-1 text-sm text-muted">
        {retrieval.cases} questions ({retrieval.answerable} answerable) over {retrieval.documents} documents; every configuration sees the same questions and labels.
      </p>
      <p role="note" className="mt-2 text-xs text-muted">{retrieval.note}</p>
      {Object.entries(retrieval.chunking).map(([strategy, data]) => (
        <div key={strategy} className="mt-5 overflow-x-auto">
          <h3 className="text-sm font-medium">Chunking: {strategy} ({data.chunks} chunks)</h3>
          <table className="mt-2 w-full min-w-[640px] text-left text-sm">
            <thead className="text-xs text-muted">
              <tr>
                <th className="py-1 pr-3 font-normal">Configuration</th>
                {[`P@${k}`, `R@${k}`, "MAP", "MRR", `nDCG@${k}`, `Hit@${k}`, "Dup", "Retr ms", "Rerank ms", "Total ms"].map((h) => (
                  <th key={h} className="px-2 py-1 text-right font-normal">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-line tabular-nums">
              {data.configs.map((c) => (
                <tr key={c.name}>
                  <td className="py-1.5 pr-3">{c.label}</td>
                  <td className="px-2 text-right">{f3(c.metrics[`precision@${k}`])}</td>
                  <td className="px-2 text-right">{f3(c.metrics[`recall@${k}`])}</td>
                  <td className="px-2 text-right">{f3(c.metrics.map)}</td>
                  <td className="px-2 text-right">{f3(c.metrics.mrr)}</td>
                  <td className="px-2 text-right">{f3(c.metrics[`ndcg@${k}`])}</td>
                  <td className="px-2 text-right">{f3(c.metrics[`hit@${k}`])}</td>
                  <td className="px-2 text-right">{f3(c.metrics.duplicate_rate)}</td>
                  <td className="px-2 text-right">{ms(c.latency_ms.retrieval_mean)}</td>
                  <td className="px-2 text-right">{ms(c.latency_ms.rerank_mean)}</td>
                  <td className="px-2 text-right">{ms(c.latency_ms.total_mean)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </section>
  );
}

/** Internal benchmark page. Always labelled as such, with the environment the numbers came from. */
export function EvaluationView() {
  const { data, loading, error, status, reload } = useFetch(() => api.evaluationReport(), "report");
  return (
    <div>
      <h1 className="flex items-center gap-3 font-serif text-4xl font-medium tracking-tight">
        <FlaskConical className="size-7 text-accent" aria-hidden /> Evaluation
      </h1>
      <div role="note" data-testid="eval-notice" className="mt-4 rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm">
        <strong>Internal benchmark.</strong> {data?.notice ?? "Small hand-written datasets scored with deterministic heuristics; not a measure of absolute quality."}
      </div>

      {loading && !data ? (
        <div role="status" aria-label="Loading report" className="mt-6 grid gap-6 lg:grid-cols-2">
          <Skeleton className="h-80" />
          <Skeleton className="h-80" />
        </div>
      ) : error && !data ? (
        <div className="mt-6">
          <ErrorState message={status === 404 ? "No evaluation report has been generated yet. Run `python -m app.services.evaluation.cli`." : error} onRetry={status === 404 ? undefined : () => void reload()} />
        </div>
      ) : data ? (
        <>
          <p className="mt-4 text-sm text-muted" data-testid="eval-environment">
            Run mode: <strong>{data.environment.mode}</strong> · {formatDate(data.generated_at)} ·{" "}
            {Object.entries(data.environment).filter(([k]) => k !== "mode").map(([k, v]) => `${k}: ${v}`).join(" · ")}
          </p>
          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            {data.rag && <RagCard rag={data.rag} />}
            {data.agent && <AgentCard agent={data.agent} />}
          </div>
          {data.retrieval && <RetrievalCard retrieval={data.retrieval} />}
          <section className="mt-6 rounded-xl border border-line bg-surface p-6 text-sm">
            <h2 className="font-serif text-xl font-medium">How to read this</h2>
            <ul className="mt-3 list-disc space-y-1.5 pl-5 text-muted">
              {data.caveats.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
          </section>
        </>
      ) : null}
    </div>
  );
}
