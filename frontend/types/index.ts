export interface User {
  id: string;
  name: string;
  email: string;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  user: User;
}

export interface Project {
  id: string;
  title: string;
  description: string;
  created_at: string;
  updated_at: string;
}

export interface ResearchSession {
  id: string;
  project_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export type MessageRole = "user" | "assistant" | "system";

export type ResearchMode = "auto" | "documents" | "web" | "both";

/** One high-level research step (never model reasoning). */
export interface TraceStep {
  /** Agent steps are numbered and carry `action` + `summary`; fixed-workflow steps are named (`step` is a string). */
  step: number | string;
  status?: string | null;
  detail?: string | null;
  action?: string | null;
  summary?: string | null;
}

/** A citation. Built by the backend from retrieved chunks / search results, never from model text. */
export interface Source {
  index: number;
  /** Messages stored before web research have no type and are documents. */
  type?: "document" | "web";
  title?: string | null;
  // document sources
  document_id?: string | null;
  chunk_id?: string | null;
  filename?: string | null;
  page?: number | null;
  score?: number | null;
  // web sources
  url?: string | null;
  domain?: string | null;
  published_date?: string | null;
  retrieved_at?: string | null;
  snippet?: string | null;
}

export type DocumentStatus = "UPLOADED" | "PROCESSING" | "READY" | "FAILED";

export interface ProjectDocument {
  id: string;
  project_id: string;
  filename: string;
  file_type: "pdf" | "docx" | "txt" | "md";
  file_size: number;
  status: DocumentStatus;
  chunk_count: number;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChatExchange {
  user_message: Message;
  assistant_message: Message | null;
  /** Things worth knowing even though an answer exists (e.g. some pages couldn't be read). */
  warnings?: string[];
  /** Why there is no answer (the question itself is still saved). */
  error: string | null;
}

export interface Message {
  id: string;
  session_id: string;
  role: MessageRole;
  content: string;
  created_at: string;
  /** Citations for assistant answers, determined by the backend. */
  sources?: Source[];
  /** High-level research steps for automatic answers. */
  research_trace?: TraceStep[];
  /** Counts and time shown under the answer: sources used, research steps, duration. */
  research_stats?: ResearchStats | null;
  /** Client-only: message is still being saved. */
  pending?: boolean;
}

export interface ResearchStats {
  sources_used: number;
  steps: number;
  duration_ms: number | null;
}

export interface RunCounts {
  total: number;
  completed: number;
  failed: number;
  success_rate: number | null;
}

export interface ProjectAnalytics {
  documents: number;
  documents_ready: number;
  documents_failed: number;
  sessions: number;
  research_runs: RunCounts;
  avg_duration_ms: number | null;
  avg_sources_per_query: number | null;
  avg_iterations: number | null;
  avg_tool_calls: number | null;
  source_usage: { document_sources: number; web_sources: number; runs_using_documents: number; runs_using_web: number };
}

export interface MetricValue {
  mean: number | null;
  n: number;
}

export interface EvaluationReport {
  generated_at: string;
  notice: string;
  environment: Record<string, string>;
  caveats: string[];
  rag?: {
    questions: number;
    answerable: number;
    unanswerable: number;
    top_k: number;
    metrics: Record<string, MetricValue>;
    avg_retrieval_ms: number | null;
    errors: number;
    cases: Array<Record<string, unknown>>;
  } | null;
  retrieval?: RetrievalEvaluation | null;
  agent?: {
    cases?: number;
    skipped?: string;
    metrics?: Record<string, MetricValue>;
    by_category?: Record<string, { cases: number; tool_selection_correct: number; completed: number }>;
    cases_detail?: Array<Record<string, unknown>>;
  } | null;
}

export interface RetrievalConfigResult {
  name: string;
  label: string;
  metrics: Record<string, number | null>;
  by_category: Record<string, Record<string, number | null>>;
  abstention_signal: { answerable_top_score: number | null; unanswerable_top_score: number | null; separability: number | null };
  latency_ms: { retrieval_mean: number | null; rerank_mean: number | null; total_mean: number | null; total_p95: number | null };
  reranker_applied: string | null;
}

export interface RetrievalEvaluation {
  k: number;
  cases: number;
  answerable: number;
  documents: number;
  note: string;
  chunking: Record<string, { chunks: number; unlabelled_answerable_cases: string[]; configs: RetrievalConfigResult[] }>;
}
