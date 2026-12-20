"use client";

import { FileText, Upload, X } from "lucide-react";
import { useRef, useState } from "react";
import { toast } from "sonner";

import { DocumentDetailsDialog } from "@/components/workspace/document-details-dialog";
import { StatusBadge } from "@/components/workspace/status-badge";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { Skeleton } from "@/components/ui/skeleton";
import { ALLOWED_EXTENSIONS, MAX_UPLOAD_MB, type DocumentsState } from "@/hooks/use-documents";
import { ApiError } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { ProjectDocument } from "@/types";

export function DocumentsPanel({ state }: { state: DocumentsState }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selected, setSelected] = useState<ProjectDocument | null>(null);
  const [deleting, setDeleting] = useState<ProjectDocument | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const { documents, uploads, initialLoading, error } = state;

  async function confirmDelete() {
    if (!deleting) return;
    setDeleteBusy(true);
    try {
      await state.remove(deleting);
      toast.success("Document deleted");
      setDeleting(null);
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : "Couldn't delete the document.");
    } finally {
      setDeleteBusy(false);
    }
  }

  return (
    <div>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept={ALLOWED_EXTENSIONS.map((e) => `.${e}`).join(",")}
        className="sr-only"
        tabIndex={-1}
        aria-label="Choose documents to upload"
        data-testid="document-input"
        onChange={(e) => {
          const files = Array.from(e.target.files ?? []);
          e.target.value = ""; // allow re-selecting the same file
          if (files.length) void state.upload(files);
        }}
      />
      <Button variant="secondary" size="sm" className="w-full" onClick={() => inputRef.current?.click()}>
        <Upload className="size-4" aria-hidden />
        Upload document
      </Button>
      <p className="mt-1.5 text-xs text-muted">PDF, DOCX, TXT or Markdown, up to {MAX_UPLOAD_MB} MB.</p>

      <ul className="mt-3 space-y-2" aria-label="Documents">
        {uploads.map((u) => (
          <li key={u.id} className={cn("rounded-lg border px-3 py-2 text-sm", u.error ? "border-danger/30 bg-danger-soft" : "border-line bg-surface")}>
            <div className="flex items-start gap-2">
              <FileText className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
              <div className="min-w-0 flex-1">
                <p className="truncate font-medium">{u.name}</p>
                {u.error ? (
                  <p role="alert" className="mt-0.5 text-xs text-danger">
                    {u.error}
                  </p>
                ) : (
                  <>
                    <div
                      role="progressbar"
                      aria-label={`Uploading ${u.name}`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={Math.round(u.progress * 100)}
                      className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-line"
                    >
                      <div className="h-full bg-accent transition-[width]" style={{ width: `${Math.round(u.progress * 100)}%` }} />
                    </div>
                    <p className="mt-1 text-xs text-muted">{u.progress >= 1 ? "Saving…" : `Uploading ${Math.round(u.progress * 100)}%`}</p>
                  </>
                )}
              </div>
              {u.error && (
                <button type="button" aria-label={`Dismiss ${u.name}`} onClick={() => state.dismissUpload(u.id)} className="rounded p-0.5 text-danger hover:bg-danger/10">
                  <X className="size-4" />
                </button>
              )}
            </div>
          </li>
        ))}

        {initialLoading ? (
          <li aria-hidden>
            <Skeleton className="h-14" />
          </li>
        ) : error && documents.length === 0 ? (
          <li role="alert" className="text-sm text-danger">
            {error}{" "}
            <button type="button" className="underline underline-offset-4" onClick={() => void state.reload()}>
              Try again
            </button>
          </li>
        ) : documents.length === 0 && uploads.length === 0 ? (
          <li className="rounded-lg border border-dashed border-line bg-paper/60 px-3 py-4 text-sm leading-relaxed text-muted">
            No documents yet. Upload one to ask questions about it.
          </li>
        ) : (
          documents.map((d) => (
            <li key={d.id}>
              <button
                type="button"
                onClick={() => setSelected(d)}
                aria-label={`${d.filename}, ${d.status.toLowerCase()}. Show details`}
                className="w-full rounded-lg border border-line bg-surface px-3 py-2 text-left transition-colors hover:border-accent/50"
              >
                <span className="flex items-start gap-2">
                  <FileText className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-sm font-medium">{d.filename}</span>
                    <span className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1">
                      <StatusBadge status={d.status} />
                      {d.status === "READY" && <span className="text-xs text-muted">{d.chunk_count} {d.chunk_count === 1 ? "chunk" : "chunks"}</span>}
                    </span>
                    {d.status === "FAILED" && d.error && <span className="mt-1 line-clamp-2 block text-xs text-danger">{d.error}</span>}
                  </span>
                </span>
              </button>
            </li>
          ))
        )}
      </ul>

      <DocumentDetailsDialog
        document={selected}
        onOpenChange={(open) => !open && setSelected(null)}
        onDelete={(doc) => {
          setSelected(null);
          setDeleting(doc);
        }}
      />
      <ConfirmDialog
        open={deleting !== null}
        onOpenChange={(o) => !o && !deleteBusy && setDeleting(null)}
        title="Delete this document?"
        description={`“${deleting?.filename ?? ""}” and everything extracted from it will be removed. Answers won't use it anymore. Past answers keep their source labels.`}
        confirmLabel="Delete document"
        loading={deleteBusy}
        onConfirm={() => void confirmDelete()}
      />
    </div>
  );
}
