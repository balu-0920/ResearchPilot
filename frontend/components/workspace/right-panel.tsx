import { Activity, BarChart3, BookOpen, FileText } from "lucide-react";
import type { ReactNode } from "react";

import { DocumentsPanel } from "@/components/workspace/documents-panel";
import { ProjectAnalyticsView } from "@/components/workspace/project-analytics";
import type { DocumentsState } from "@/hooks/use-documents";

function Section({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <section className="border-b border-line px-5 py-5 last:border-b-0">
      <h2 className="flex items-center gap-2 text-sm font-medium">
        {icon}
        {title}
      </h2>
      <div className="mt-3">{children}</div>
    </section>
  );
}

const note = "rounded-lg border border-dashed border-line bg-paper/60 px-3 py-4 text-sm leading-relaxed text-muted";

export function RightPanel({ documents, projectId, refreshKey }: { documents: DocumentsState; projectId: string; refreshKey: number }) {
  const docs = documents.documents;
  const ready = docs.filter((d) => d.status === "READY").length;
  const processing = docs.filter((d) => d.status === "UPLOADED" || d.status === "PROCESSING").length;
  const failed = docs.filter((d) => d.status === "FAILED").length;
  const summary =
    docs.length === 0
      ? "No documents yet."
      : [`${ready} ready`, processing > 0 ? `${processing} processing` : null, failed > 0 ? `${failed} failed` : null].filter(Boolean).join(", ") + ".";

  return (
    <div className="h-full overflow-y-auto bg-surface">
      <Section icon={<FileText className="size-4 text-accent" aria-hidden />} title="Documents">
        <DocumentsPanel state={documents} />
      </Section>
      <Section icon={<BookOpen className="size-4 text-accent" aria-hidden />} title="Sources">
        <p className={note}>Each answer lists the passages and web pages it cites directly beneath it.</p>
      </Section>
      <Section icon={<Activity className="size-4 text-accent" aria-hidden />} title="Research status">
        <p className={note} role="status">
          {summary}
        </p>
      </Section>
      <Section icon={<BarChart3 className="size-4 text-accent" aria-hidden />} title="Project analytics">
        <ProjectAnalyticsView projectId={projectId} refreshKey={refreshKey} />
      </Section>
    </div>
  );
}
