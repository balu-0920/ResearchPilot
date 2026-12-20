"use client";

import { Fragment, useState } from "react";

import { ResearchTrace } from "@/components/workspace/research-trace";
import { SourceList } from "@/components/workspace/source-list";
import { cn, formatTime } from "@/lib/utils";
import type { Message, Source } from "@/types";

const CITATION = /\[(\d+)\]/g;

/** Splits answer text into plain text and [n] citation markers. Only numbers that match a returned source become interactive. */
function AnswerText({ text, sources, onCite }: { text: string; sources: Source[]; onCite: (index: number) => void }) {
  const known = new Map(sources.map((s) => [s.index, s]));
  const parts: React.ReactNode[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    const n = Number(match[1]);
    const start = match.index ?? 0;
    if (!known.has(n)) continue;
    if (start > last) parts.push(text.slice(last, start));
    const s = known.get(n)!;
    const label = s.filename ?? s.title ?? s.domain ?? "source";
    parts.push(
      <button
        key={`${start}-${n}`}
        type="button"
        onClick={() => onCite(n)}
        aria-label={`Show source ${n}: ${label}`}
        title={label}
        className="mx-0.5 inline-flex min-w-5 items-center justify-center rounded-md bg-accent-soft px-1 align-baseline text-xs font-semibold text-accent hover:bg-accent hover:text-white focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
      >
        {n}
      </button>,
    );
    last = start + match[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return (
    <p className="whitespace-pre-wrap break-words">
      {parts.map((p, i) => (
        <Fragment key={i}>{p}</Fragment>
      ))}
    </p>
  );
}

export function MessageBubble({ message }: { message: Message }) {
  const mine = message.role === "user";
  const sources = message.sources ?? [];
  const [active, setActive] = useState<number | null>(null);

  function cite(index: number) {
    setActive(index);
    // Let the list render the open preview first, then bring the source into view.
    requestAnimationFrame(() => document.getElementById(`src-${message.id}-${index}`)?.scrollIntoView({ block: "nearest", behavior: "smooth" }));
  }

  return (
    <div className={cn("flex flex-col", mine ? "items-end" : "items-start")}>
      <div
        className={cn(
          "max-w-[85%] rounded-2xl px-4 py-2.5 text-[15px] leading-relaxed",
          mine ? "rounded-br-md bg-accent text-white" : "rounded-bl-md border border-line bg-surface",
          message.pending && "opacity-60",
        )}
      >
        {mine ? <p className="whitespace-pre-wrap break-words">{message.content}</p> : <AnswerText text={message.content} sources={sources} onCite={cite} />}
        {!mine && sources.length > 0 && <SourceList sources={sources} messageId={message.id} active={active} onToggle={(i) => setActive((cur) => (cur === i ? null : i))} />}
        {!mine && !message.pending && (message.research_trace ?? []).length > 0 && sources.length === 0 && (
          <p className="mt-2 text-xs text-muted" data-testid="no-sources-note">
            No documents or web pages were cited. Try rephrasing the question, add documents, or ask about something more specific.
          </p>
        )}
        {!mine && <ResearchTrace steps={message.research_trace ?? []} stats={message.research_stats} />}
      </div>
      <p className="mt-1 px-1 text-xs text-muted">
        {mine ? "You" : "Assistant"}, {message.pending ? "sending…" : formatTime(message.created_at)}
      </p>
    </div>
  );
}
