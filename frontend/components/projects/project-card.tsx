import { Pencil, Trash2 } from "lucide-react";
import Link from "next/link";

import { Button } from "@/components/ui/button";
import { formatDate, formatRelative } from "@/lib/utils";
import type { Project } from "@/types";

interface ProjectCardProps {
  project: Project;
  onRename: (p: Project) => void;
  onDelete: (p: Project) => void;
}

export function ProjectCard({ project, onRename, onDelete }: ProjectCardProps) {
  return (
    <article className="group relative flex flex-col rounded-xl border border-line bg-surface p-5 transition-colors hover:border-accent/50">
      <Link href={`/projects/${project.id}`} aria-label={`Open ${project.title}`} className="absolute inset-0 rounded-xl" />
      <div className="flex items-start justify-between gap-2">
        <h3 className="font-serif text-xl font-medium leading-snug break-words">{project.title}</h3>
        <div className="relative z-10 -mr-2 -mt-1 flex shrink-0">
          <Button variant="ghost" size="icon" aria-label={`Rename ${project.title}`} onClick={() => onRename(project)}>
            <Pencil className="size-4" />
          </Button>
          <Button variant="ghost" size="icon" aria-label={`Delete ${project.title}`} onClick={() => onDelete(project)} className="hover:text-danger">
            <Trash2 className="size-4" />
          </Button>
        </div>
      </div>
      <p className="mt-2 line-clamp-2 min-h-10 text-sm leading-relaxed text-muted">
        {project.description || "No description yet."}
      </p>
      <dl className="mt-5 grid grid-cols-2 gap-3 border-t border-line pt-4 text-xs">
        <div>
          <dt className="text-muted">Created</dt>
          <dd className="mt-0.5 font-medium">{formatDate(project.created_at)}</dd>
        </div>
        <div>
          <dt className="text-muted">Last updated</dt>
          <dd className="mt-0.5 font-medium">{formatRelative(project.updated_at)}</dd>
        </div>
      </dl>
    </article>
  );
}

export function ProjectCardSkeleton() {
  return (
    <div className="rounded-xl border border-line bg-surface p-5" aria-hidden>
      <div className="h-6 w-2/3 animate-pulse rounded bg-line/70" />
      <div className="mt-3 h-4 w-full animate-pulse rounded bg-line/70" />
      <div className="mt-2 h-4 w-4/5 animate-pulse rounded bg-line/70" />
      <div className="mt-8 h-8 w-full animate-pulse rounded bg-line/70" />
    </div>
  );
}
