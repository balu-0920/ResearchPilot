import { clearToken, getToken } from "@/lib/token";
import type {
  ChatExchange, EvaluationReport, Message, ProjectAnalytics, ResearchMode, Project, ProjectDocument, ResearchSession, TokenResponse, User,
} from "@/types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  /** Seconds to wait before retrying (rate limits). */
  retryAfter?: number;
  /** Short support reference (the server's X-Request-ID), shown for unexpected server errors. */
  requestId?: string;
  constructor(message: string, status: number, extra: { retryAfter?: number; requestId?: string } = {}) {
    super(message);
    this.status = status;
    this.retryAfter = extra.retryAfter;
    this.requestId = extra.requestId;
  }
}

/** How long a research request may run before the browser gives up (the server has its own, shorter limits). */
export const RESEARCH_TIMEOUT_MS = 180_000;

/**
 * One place that turns an HTTP failure into a message a person can act on. Backend messages for 4xx/502/503 are written to be
 * shown as-is; a bare 500 or an unreadable body never shows raw server text, only a generic message and a reference id.
 */
export function apiErrorFrom(status: number, detail: unknown, headers: Headers | null, fallback: string, authenticated = true): ApiError {
  const requestId = headers?.get("x-request-id")?.slice(0, 8) || undefined;
  const retry = Number(headers?.get("retry-after"));
  const retryAfter = Number.isFinite(retry) && retry > 0 ? retry : undefined;
  const text = detailToMessage(detail, "");
  let message: string;
  if (status === 401 && authenticated) message = "Your session has expired. Please sign in again.";
  else if (status === 429) message = text || `Too many requests. Please wait${retryAfter ? ` ${retryAfter} seconds` : " a moment"} and try again.`;
  else if (status === 413) message = text || "That file is too large.";
  else if (status === 504 || status === 408) message = "The server took too long to respond. Try again, or ask a more specific question.";
  else if (status >= 500 && (!text || status === 500)) message = `Something went wrong on our side. Please try again${requestId ? ` (reference ${requestId})` : ""}.`;
  else message = text || fallback;
  return new ApiError(message, status, { retryAfter, requestId });
}

function detailToMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    // FastAPI validation errors: [{ loc: [...], msg: "..." }]
    const first = detail[0] as { loc?: (string | number)[]; msg?: string };
    const field = first.loc?.filter((p) => p !== "body").join(".");
    const msg = (first.msg ?? "").replace(/^Value error, /, "");
    return field ? `${field}: ${msg}` : msg || fallback;
  }
  return fallback;
}

let onUnauthorized: (() => void) | null = null;
export function setUnauthorizedHandler(fn: (() => void) | null) {
  onUnauthorized = fn;
}

async function request<T>(path: string, init: { method?: string; body?: unknown; auth?: boolean } = {}): Promise<T> {
  const { method = "GET", body, auth = true } = init;
  const headers: Record<string, string> = {};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const token = auth ? getToken() : null;
  if (token) headers["Authorization"] = `Bearer ${token}`;

  let res: Response;
  try {
    res = await fetch(`${API_URL}/api${path}`, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError("Can't reach the server. Check your connection and try again.", 0);
  }

  if (res.status === 401 && auth) {
    clearToken();
    onUnauthorized?.();
  }
  if (!res.ok) {
    let detail: unknown;
    try {
      detail = (await res.json()).detail;
    } catch {
      /* non-JSON error body */
    }
    throw apiErrorFrom(res.status, detail, res.headers, `Request failed (${res.status})`, auth);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

/** Upload with real progress events (fetch can't report upload progress). */
function uploadDocument(projectId: string, file: File, onProgress?: (fraction: number) => void): Promise<ProjectDocument> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/api/projects/${projectId}/documents/upload`);
    const token = getToken();
    if (token) xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress?.(e.loaded / e.total);
    };
    xhr.onerror = () => reject(new ApiError("Can't reach the server. Check your connection and try again.", 0));
    xhr.onload = () => {
      let body: unknown;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* non-JSON body */
      }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body as ProjectDocument);
      if (xhr.status === 401) {
        clearToken();
        onUnauthorized?.();
      }
      const detail = (body as { detail?: unknown } | undefined)?.detail;
      const headers = new Headers();
      for (const name of ["x-request-id", "retry-after"]) {
        const value = xhr.getResponseHeader(name);
        if (value) headers.set(name, value);
      }
      reject(apiErrorFrom(xhr.status, detail, headers, `Upload failed (${xhr.status})`));
    };
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}

export type ChatStage =
  | "understanding_question"
  | "searching_documents"
  | "searching_web"
  | "reading_sources"
  | "combining"
  | "comparing"
  | "verifying_claims"
  | "checking_evidence"
  | "generating"
  | "verifying";

/**
 * Send a message and receive real progress from the server (newline-delimited JSON):
 * `{type:"stage", stage}` lines while it works, then one `{type:"result", exchange}` line.
 */
async function sendMessageStream(
  sessionId: string,
  content: string,
  mode: ResearchMode,
  onStage: (stage: ChatStage) => void,
): Promise<ChatExchange> {
  const token = getToken();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), RESEARCH_TIMEOUT_MS);
  const timedOut = () => new ApiError("The research took too long and was stopped. Try a more specific question.", 408);
  let res: Response;
  try {
    res = await fetch(`${API_URL}/api/sessions/${sessionId}/messages/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      body: JSON.stringify({ content, mode }),
      signal: controller.signal,
    });
  } catch {
    clearTimeout(timer);
    throw controller.signal.aborted ? timedOut() : new ApiError("Can't reach the server. Check your connection and try again.", 0);
  }
  if (res.status === 401) {
    clearToken();
    onUnauthorized?.();
  }
  if (!res.ok || !res.body) {
    clearTimeout(timer);
    let detail: unknown;
    try {
      detail = (await res.json()).detail;
    } catch {
      /* non-JSON error body */
    }
    throw apiErrorFrom(res.status, detail, res.headers, `Request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result: ChatExchange | null = null;
  const handle = (line: string) => {
    if (!line.trim()) return;
    const event = JSON.parse(line) as { type: string; stage?: ChatStage; exchange?: ChatExchange; detail?: string };
    if (event.type === "stage" && event.stage) onStage(event.stage);
    else if (event.type === "result" && event.exchange) result = event.exchange;
    else if (event.type === "error") throw new ApiError(event.detail ?? "Something went wrong.", 500);
  };
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      lines.forEach(handle);
    }
    handle(buffer);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw controller.signal.aborted ? timedOut() : new ApiError("The connection was interrupted. Reload to see whether your answer arrived.", 0);
  } finally {
    clearTimeout(timer);
  }
  if (!result) throw new ApiError("The connection was interrupted. Reload to see whether your answer arrived.", 0);
  return result;
}

export const api = {
  register: (data: { name: string; email: string; password: string }) =>
    request<TokenResponse>("/auth/register", { method: "POST", body: data, auth: false }),
  login: (data: { email: string; password: string }) =>
    request<TokenResponse>("/auth/login", { method: "POST", body: data, auth: false }),
  me: () => request<User>("/auth/me"),
  logout: () => request<void>("/auth/logout", { method: "POST" }),

  listProjects: () => request<Project[]>("/projects"),
  getProject: (id: string) => request<Project>(`/projects/${id}`),
  createProject: (data: { title: string; description: string }) =>
    request<Project>("/projects", { method: "POST", body: data }),
  updateProject: (id: string, data: { title?: string; description?: string }) =>
    request<Project>(`/projects/${id}`, { method: "PUT", body: data }),
  deleteProject: (id: string) => request<void>(`/projects/${id}`, { method: "DELETE" }),

  listSessions: (projectId: string) => request<ResearchSession[]>(`/projects/${projectId}/sessions`),
  createSession: (projectId: string, title?: string) =>
    request<ResearchSession>(`/projects/${projectId}/sessions`, { method: "POST", body: title ? { title } : {} }),

  listMessages: (sessionId: string) => request<Message[]>(`/sessions/${sessionId}/messages`),
  sendMessage: (sessionId: string, content: string, mode: ResearchMode = "documents") =>
    request<ChatExchange>(`/sessions/${sessionId}/messages`, { method: "POST", body: { content, mode } }),
  sendMessageStream,

  projectAnalytics: (projectId: string) => request<ProjectAnalytics>(`/projects/${projectId}/analytics`),
  evaluationReport: () => request<EvaluationReport>("/evaluation/report"),

  listDocuments: (projectId: string) => request<ProjectDocument[]>(`/projects/${projectId}/documents`),
  uploadDocument,
  deleteDocument: (id: string) => request<void>(`/documents/${id}`, { method: "DELETE" }),
};
