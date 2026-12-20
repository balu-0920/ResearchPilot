"use client";

import { Trash2 } from "lucide-react";

import { StatusBadge } from "@/components/workspace/status-badge";
import { Button } from "@/components/ui/button";
import { Modal } from "@/components/ui/modal";
import { formatBytes, formatDate, formatTime } from "@/lib/utils";
import type { ProjectDocument } from "@/types";

interface Props {
  document: ProjectDocument | null;
  onOpenChange: (open: boolean) => void;
  onDelete: (doc: ProjectDocument) => void;
}

export function DocumentDetailsDialog({ document: doc, onOpenChange, onDelete }: Props) {
  return (
    <Modal open={doc !== null} onOpenChange={onOpenChange} title="Document details">
      {doc && (
        <>
          <dl className="grid grid-cols-[7rem_1fr] gap-y-3 text-sm">
            <dt className="text-muted">Filename</dt>
            <dd className="break-all font-medium">{doc.filename}</dd>
            <dt className="text-muted">Type</dt>
            <dd>{doc.file_type.toUpperCase()}</dd>
            <dt className="text-muted">Size</dt>
            <dd>{formatBytes(doc.file_size)}</dd>
            <dt className="text-muted">Uploaded</dt>
            <dd>
              {formatDate(doc.created_at)}, {formatTime(doc.created_at)}
            </dd>
            <dt className="text-muted">Status</dt>
            <dd>
              <StatusBadge status={doc.status} />
            </dd>
            <dt className="text-muted">Chunks</dt>
            <dd>{doc.status === "READY" ? doc.chunk_count : "—"}</dd>
            {doc.error && (
              <>
                <dt className="text-muted">Problem</dt>
                <dd className="text-danger">{doc.error}</dd>
              </>
            )}
          </dl>
          <div className="mt-6 flex justify-between gap-2 border-t border-line pt-4">
            <Button variant="ghost" className="text-danger hover:bg-danger-soft hover:text-danger" onClick={() => onDelete(doc)}>
              <Trash2 className="size-4" aria-hidden />
              Delete
            </Button>
            <Button variant="secondary" onClick={() => onOpenChange(false)}>
              Close
            </Button>
          </div>
        </>
      )}
    </Modal>
  );
}
