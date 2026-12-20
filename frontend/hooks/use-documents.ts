"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { useFetch } from "@/hooks/use-fetch";
import { api, ApiError } from "@/lib/api";
import type { ProjectDocument } from "@/types";

export const ALLOWED_EXTENSIONS = ["pdf", "docx", "txt", "md", "markdown"];
/** Mirrors the server default (MAX_UPLOAD_MB); the server is the authority. */
export const MAX_UPLOAD_MB = 10;

export interface UploadItem {
  id: string;
  name: string;
  progress: number; // 0..1; 1 means "sent, waiting for the server to accept it"
  error: string | null;
}

function validate(file: File): string | null {
  const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
  if (!ALLOWED_EXTENSIONS.includes(ext)) return "Unsupported file type. Upload a PDF, DOCX, TXT or Markdown file.";
  if (file.size === 0) return "The file is empty.";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `The file is too large. The limit is ${MAX_UPLOAD_MB} MB.`;
  return null;
}

/** Documents for a project: list, upload with progress, delete, and polling while any are processing. */
export function useDocuments(projectId: string) {
  const list = useFetch(() => api.listDocuments(projectId), projectId);
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const counter = useRef(0);

  const documents = list.data ?? [];
  const hasPending = documents.some((d) => d.status === "UPLOADED" || d.status === "PROCESSING");
  const reload = list.reload;

  useEffect(() => {
    if (!hasPending) return;
    const timer = setInterval(() => void reload(), 2000);
    return () => clearInterval(timer);
  }, [hasPending, reload]);

  const patchUpload = (id: string, patch: Partial<UploadItem>) =>
    setUploads((prev) => prev.map((u) => (u.id === id ? { ...u, ...patch } : u)));

  const upload = useCallback(
    async (files: File[]) => {
      await Promise.all(
        files.map(async (file) => {
          const id = `upload-${++counter.current}`;
          const problem = validate(file);
          setUploads((prev) => [...prev, { id, name: file.name, progress: 0, error: problem }]);
          if (problem) return;
          try {
            const doc = await api.uploadDocument(projectId, file, (p) => patchUpload(id, { progress: p }));
            list.setData((prev) => [doc, ...(prev ?? []).filter((d) => d.id !== doc.id)]);
            setUploads((prev) => prev.filter((u) => u.id !== id));
          } catch (err) {
            const message = err instanceof ApiError ? err.message : "Upload failed. Try again.";
            patchUpload(id, { error: message });
            toast.error(`${file.name}: ${message}`);
          }
        }),
      );
    },
    [projectId, list],
  );

  const dismissUpload = useCallback((id: string) => setUploads((prev) => prev.filter((u) => u.id !== id)), []);

  const remove = useCallback(
    async (doc: ProjectDocument) => {
      await api.deleteDocument(doc.id);
      list.setData((prev) => (prev ?? []).filter((d) => d.id !== doc.id));
    },
    [list],
  );

  return {
    documents,
    error: list.error,
    initialLoading: list.loading && !list.data,
    reload,
    uploads,
    upload,
    dismissUpload,
    remove,
  };
}

export type DocumentsState = ReturnType<typeof useDocuments>;
