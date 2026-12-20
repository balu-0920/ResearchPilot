"use client";

import { Loader2, MessagesSquare } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { Composer } from "@/components/workspace/composer";
import { MessageBubble } from "@/components/workspace/message-bubble";
import { EmptyState } from "@/components/ui/empty-state";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { useFetch } from "@/hooks/use-fetch";
import { api, ApiError, type ChatStage } from "@/lib/api";
import type { Message } from "@/types";

const STAGE_LABEL: Record<ChatStage, string> = {
  understanding_question: "Understanding your question…",
  searching_documents: "Searching your documents…",
  searching_web: "Searching the web…",
  reading_sources: "Reading sources…",
  combining: "Combining sources…",
  comparing: "Comparing sources…",
  verifying_claims: "Verifying claims…",
  checking_evidence: "Checking evidence…",
  generating: "Generating answer…",
  verifying: "Verifying sources…",
};

/**
 * Conversation view for one session. Sending a message stores it, answers it on the server (the research
 * workflow picks documents, the web or both by itself), and returns the stored question and answer.
 */
export function ChatPanel({ sessionId, onActivity, readyDocuments }: { sessionId: string; onActivity: () => void; readyDocuments: number }) {
  const { data, loading, error, reload, setData } = useFetch(() => api.listMessages(sessionId), sessionId);
  const endRef = useRef<HTMLDivElement>(null);
  const [answering, setAnswering] = useState(false);
  const [answerError, setAnswerError] = useState<string | null>(null);
  const [notices, setNotices] = useState<string[]>([]);
  const [stage, setStage] = useState<ChatStage | null>(null);
  const [slow, setSlow] = useState(false);
  const messages = data ?? [];

  // Long research is normal (searching, reading pages, verifying): after a while say so instead of looking frozen.
  useEffect(() => {
    if (!answering) {
      setSlow(false);
      return;
    }
    const timer = setTimeout(() => setSlow(true), 15_000);
    return () => clearTimeout(timer);
  }, [answering]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [messages.length, answering, answerError, stage]);

  const send = useCallback(
    async (content: string): Promise<boolean> => {
      const tempId = `tmp-${Date.now()}`;
      const optimistic: Message = {
        id: tempId,
        session_id: sessionId,
        role: "user",
        content,
        created_at: new Date().toISOString(),
        pending: true,
      };
      setData((prev) => [...(prev ?? []), optimistic]);
      setAnswerError(null);
      setNotices([]);
      setStage(null);
      setAnswering(true);
      try {
        const exchange = await api.sendMessageStream(sessionId, content, "auto", setStage);
        setData((prev) => {
          const next = (prev ?? []).map((m) => (m.id === tempId ? exchange.user_message : m));
          return exchange.assistant_message ? [...next, exchange.assistant_message] : next;
        });
        if (exchange.error) setAnswerError(exchange.error); // the question is saved; only the answer failed
        setNotices(exchange.warnings ?? []);
        onActivity();
        return true;
      } catch (err) {
        setData((prev) => (prev ?? []).filter((m) => m.id !== tempId));
        toast.error(err instanceof ApiError ? err.message : "Message wasn't saved. Try again.", {
          description: err instanceof ApiError && err.status === 429 ? "You can keep working in the meantime." : undefined,
        });
        return false;
      } finally {
        setAnswering(false);
        setStage(null);
      }
    },
    [sessionId, setData, onActivity],
  );

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-3xl px-4 py-6 sm:px-6">
          {loading && !data ? (
            <div role="status" aria-label="Loading messages" className="space-y-4">
              <Skeleton className="ml-auto h-14 w-2/3" />
              <Skeleton className="ml-auto h-10 w-1/2" />
            </div>
          ) : error && !data ? (
            <ErrorState message={error} onRetry={() => void reload()} />
          ) : messages.length === 0 ? (
            <EmptyState
              icon={MessagesSquare}
              title="Ask your first question"
              description={
                readyDocuments > 0
                  ? "Ask about your uploaded documents. Answers are based on them and list the passages they came from."
                  : "Upload a document in the Documents panel, then ask questions about it. Answers cite the passages they come from."
              }
              className="mt-8"
            />
          ) : (
            <ol className="space-y-5" aria-label="Messages">
              {messages.map((m) => (
                <li key={m.id}>
                  <MessageBubble message={m} />
                </li>
              ))}
            </ol>
          )}
          {answering && (
            <div role="status" className="mt-5 flex items-center gap-2 text-sm text-muted">
              <Loader2 className="size-4 animate-spin" aria-hidden />
              {stage ? STAGE_LABEL[stage] : "Sending…"}
              {slow && <span className="text-xs">Still working. Research that reads web pages can take a minute.</span>}
            </div>
          )}
          {answerError && (
            <div role="alert" className="mt-5 rounded-lg border border-danger/30 bg-danger-soft px-3 py-2 text-sm text-danger">
              Couldn&apos;t generate an answer. {answerError} Your question was saved.
            </div>
          )}
          {notices.length > 0 && !answering && (
            <div role="status" className="mt-5 rounded-lg border border-line bg-paper px-3 py-2 text-sm text-muted">
              {notices.join(" ")}
            </div>
          )}
          <div ref={endRef} />
        </div>
      </div>
      <Composer onSend={send} disabled={loading && !data} />
    </div>
  );
}
