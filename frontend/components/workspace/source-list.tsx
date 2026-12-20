import { ExternalLink } from "lucide-react";

import { cn } from "@/lib/utils";
import type { Source } from "@/types";

function safeHttpUrl(url: string | null | undefined): string | null {
  if (!url) return null;
  try {
    const u = new URL(url);
    return u.protocol === "http:" || u.protocol === "https:" ? u.toString() : null;
  } catch {
    return null;
  }
}

function formatDate(value: string | null | undefined): string | null {
  if (!value) return null;
  const d = /^\d{4}-\d{2}-\d{2}$/.test(value) ? new Date(`${value}T00:00:00`) : null;
  return d && !Number.isNaN(d.getTime()) ? d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : value;
}

type ItemProps = { s: Source; messageId: string; active: boolean; onToggle: (index: number) => void };

function DocumentItem({ s, messageId, active, onToggle }: ItemProps) {
  const name = s.filename ?? s.title ?? "Document";
  return (
    <li id={`src-${messageId}-${s.index}`} className={cn("break-words rounded-md px-1 -mx-1", active && "bg-accent-soft")}>
      <span className="font-medium text-accent">[{s.index}]</span> {name}
      {s.page ? ` — Page ${s.page}` : ""}
      {typeof s.score === "number" && (
        <span className="text-muted" title="Similarity between the question and this passage">
          {" "}
          · relevance {Math.round(s.score * 100)}%
        </span>
      )}
      {s.snippet && (
        <>
          {" "}
          <button
            type="button"
            onClick={() => onToggle(s.index)}
            aria-expanded={active}
            className="text-xs font-medium text-accent underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-accent"
          >
            {active ? "Hide passage" : "Preview passage"}
          </button>
          {active && <blockquote className="mt-1 border-l-2 border-accent pl-2 text-xs text-muted">{s.snippet}</blockquote>}
        </>
      )}
    </li>
  );
}

function WebItem({ s, messageId, active }: ItemProps) {
  const href = safeHttpUrl(s.url);
  const date = formatDate(s.published_date);
  return (
    <li id={`src-${messageId}-${s.index}`} className={cn("break-words rounded-md px-1 -mx-1", active && "bg-accent-soft")}>
      <div>
        <span className="font-medium text-accent">[{s.index}]</span> {s.title || s.domain}
      </div>
      <div className="text-xs text-muted">
        {s.domain}
        {date ? ` · ${date}` : ""}
      </div>
      {s.snippet && <p className="mt-0.5 line-clamp-2 text-xs text-muted">{s.snippet}</p>}
      {href && (
        <a
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          aria-label={`Open source: ${s.title || s.domain}`}
          className="mt-1 inline-flex items-center gap-1 rounded-md border border-line px-2 py-0.5 text-xs font-medium text-accent hover:bg-accent-soft"
        >
          Open source <ExternalLink className="size-3" aria-hidden />
        </a>
      )}
    </li>
  );
}

/** Citations grouped by where they came from. Web links open the original page in a new tab. */
export function SourceList({ sources, messageId, active, onToggle }: { sources: Source[]; messageId: string; active: number | null; onToggle: (index: number) => void }) {
  const documents = sources.filter((s) => s.type !== "web");
  const web = sources.filter((s) => s.type === "web");
  return (
    <div className="mt-3 border-t border-line pt-2.5">
      <p className="text-xs font-medium text-muted">Sources</p>
      <ul className="mt-1 space-y-2 text-sm" aria-label="Sources used in this answer">
        {documents.length > 0 && (
          <li>
            <p className="text-[11px] font-semibold uppercase tracking-wide text-muted">Documents</p>
            <ul className="mt-0.5 space-y-0.5">
              {documents.map((s) => (
                <DocumentItem key={`d-${s.index}`} s={s} messageId={messageId} active={active === s.index} onToggle={onToggle} />
              ))}
            </ul>
          </li>
        )}
        {web.length > 0 && (
          <li>
            <p className="text-[11px] font-semibold uppercase tracking-wide text-muted">Web</p>
            <ul className="mt-0.5 space-y-2">
              {web.map((s) => (
                <WebItem key={`w-${s.index}`} s={s} messageId={messageId} active={active === s.index} onToggle={onToggle} />
              ))}
            </ul>
          </li>
        )}
      </ul>
    </div>
  );
}
