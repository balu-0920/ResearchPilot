"use client";

import { ArrowLeft, MessageSquare, Plus } from "lucide-react";
import Link from "next/link";

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { cn, formatRelative } from "@/lib/utils";
import type { Project, ResearchSession } from "@/types";

interface Props {
  project: Project;
  sessions: ResearchSession[] | null;
  sessionsLoading: boolean;
  sessionsError: string | null;
  activeId: string | null;
  creating: boolean;
  onSelect: (id: string) => void;
  onCreate: () => void;
  onRetry: () => void;
}

export function SessionSidebar({ project, sessions, sessionsLoading, sessionsError, activeId, creating, onSelect, onCreate, onRetry }: Props) {
  return (
    <div className="flex h-full flex-col bg-deep text-deep-text">
      <div className="px-5 pt-5">
        <Link href="/projects" className="inline-flex items-center gap-1.5 text-xs hover:text-white">
          <ArrowLeft className="size-3.5" aria-hidden />
          All projects
        </Link>
        <h1 className="mt-4 font-serif text-2xl font-medium leading-snug text-white break-words">{project.title}</h1>
        <p className="mt-2 line-clamp-4 text-sm leading-relaxed">{project.description || "No description."}</p>
      </div>

      <div className="mt-6 flex items-center justify-between px-5">
        <h2 className="text-sm font-medium text-white">Research sessions</h2>
      </div>
      <div className="px-4 pt-3">
        <Button variant="secondary" size="sm" className="w-full" onClick={onCreate} loading={creating}>
          {!creating && <Plus className="size-4" aria-hidden />}
          New session
        </Button>
      </div>

      <nav aria-label="Research sessions" className="mt-3 flex-1 space-y-1 overflow-y-auto px-3 pb-4">
        {sessionsLoading && !sessions ? (
          <div role="status" aria-label="Loading sessions" className="space-y-2 px-1 pt-1">
            <Skeleton className="h-10 bg-white/10" />
            <Skeleton className="h-10 bg-white/10" />
          </div>
        ) : sessionsError && !sessions ? (
          <div role="alert" className="px-2 text-sm">
            <p>{sessionsError}</p>
            <button type="button" onClick={onRetry} className="mt-1 underline underline-offset-4 hover:text-white">
              Try again
            </button>
          </div>
        ) : sessions && sessions.length === 0 ? (
          <p className="px-2 pt-2 text-sm">No sessions yet. Start one to begin asking questions.</p>
        ) : (
          sessions?.map((s) => {
            const active = s.id === activeId;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => onSelect(s.id)}
                aria-current={active ? "true" : undefined}
                className={cn(
                  "flex w-full items-start gap-2.5 rounded-md px-3 py-2 text-left transition-colors",
                  active ? "bg-white/10 text-white" : "hover:bg-white/5 hover:text-white",
                )}
              >
                <MessageSquare className="mt-0.5 size-4 shrink-0" aria-hidden />
                <span className="min-w-0">
                  <span className="block truncate text-sm font-medium">{s.title}</span>
                  <span className="block text-xs text-deep-text/70">{formatRelative(s.updated_at)}</span>
                </span>
              </button>
            );
          })
        )}
      </nav>
    </div>
  );
}
