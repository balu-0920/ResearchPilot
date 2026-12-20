"use client";

import { Info, ListTree, MessagesSquare, Plus } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";

import { ChatPanel } from "@/components/workspace/chat-panel";
import { RightPanel } from "@/components/workspace/right-panel";
import { SessionSidebar } from "@/components/workspace/session-sidebar";
import { Button } from "@/components/ui/button";
import { Drawer } from "@/components/ui/drawer";
import { EmptyState } from "@/components/ui/empty-state";
import { ErrorState } from "@/components/ui/error-state";
import { Skeleton } from "@/components/ui/skeleton";
import { useDocuments } from "@/hooks/use-documents";
import { useFetch } from "@/hooks/use-fetch";
import { api, ApiError } from "@/lib/api";
import { formatDate } from "@/lib/utils";

export function WorkspaceView({ projectId }: { projectId: string }) {
  const project = useFetch(() => api.getProject(projectId), projectId);
  const sessions = useFetch(() => api.listSessions(projectId), projectId);
  const documents = useDocuments(projectId);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [sessionsOpen, setSessionsOpen] = useState(false);
  const [detailsOpen, setDetailsOpen] = useState(false);
  const [answers, setAnswers] = useState(0); // bumps after every answer so the analytics refresh

  // Select the most recent session once sessions load.
  useEffect(() => {
    if (!activeId && sessions.data && sessions.data.length > 0) setActiveId(sessions.data[0].id);
  }, [sessions.data, activeId]);

  const createSession = useCallback(async () => {
    setCreating(true);
    try {
      const n = (sessions.data?.length ?? 0) + 1;
      const s = await api.createSession(projectId, `Session ${n}`);
      sessions.setData((prev) => [s, ...(prev ?? [])]);
      setActiveId(s.id);
      setSessionsOpen(false);
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : "Couldn't create the session.");
    } finally {
      setCreating(false);
    }
  }, [projectId, sessions]);

  const bumpActive = useCallback(() => {
    // Move the active session to the top of the list, mirroring server ordering.
    sessions.setData((prev) => {
      if (!prev) return prev;
      const cur = prev.find((s) => s.id === activeId);
      if (!cur) return prev;
      return [{ ...cur, updated_at: new Date().toISOString() }, ...prev.filter((s) => s.id !== activeId)];
    });
  }, [sessions, activeId]);

  if (project.loading && !project.data) {
    return (
      <div role="status" aria-label="Loading project" className="flex h-screen">
        <div className="hidden w-72 bg-deep lg:block" />
        <div className="flex-1 space-y-4 p-8">
          <Skeleton className="h-8 w-64" />
          <Skeleton className="h-16 w-2/3" />
        </div>
      </div>
    );
  }

  if (!project.data) {
    const notFound = project.status === 404;
    return (
      <div className="mx-auto max-w-lg px-6 py-20">
        <ErrorState
          message={notFound ? "This project doesn't exist or you don't have access to it." : project.error ?? "Couldn't load the project."}
          onRetry={notFound ? undefined : () => void project.reload()}
        />
        <p className="mt-6 text-center text-sm">
          <Link href="/projects" className="font-medium text-accent underline underline-offset-4">
            Back to projects
          </Link>
        </p>
      </div>
    );
  }

  const active = sessions.data?.find((s) => s.id === activeId) ?? null;
  const sidebar = (
    <SessionSidebar
      project={project.data}
      sessions={sessions.data}
      sessionsLoading={sessions.loading}
      sessionsError={sessions.error}
      activeId={activeId}
      creating={creating}
      onSelect={(id) => {
        setActiveId(id);
        setSessionsOpen(false);
      }}
      onCreate={() => void createSession()}
      onRetry={() => void sessions.reload()}
    />
  );

  return (
    <div className="flex h-dvh">
      <aside className="hidden w-72 shrink-0 lg:block">{sidebar}</aside>
      <Drawer open={sessionsOpen} onOpenChange={setSessionsOpen} title="Project and sessions" side="left">
        {sidebar}
      </Drawer>

      <section aria-label="Research workspace" className="flex min-w-0 flex-1 flex-col bg-paper">
        <header className="flex h-14 shrink-0 items-center gap-2 border-b border-line bg-surface px-3 sm:px-5">
          <Button variant="ghost" size="icon" className="lg:hidden" aria-label="Show project and sessions" onClick={() => setSessionsOpen(true)}>
            <ListTree className="size-5" />
          </Button>
          <div className="min-w-0 flex-1">
            <h2 className="truncate font-serif text-lg font-medium leading-tight">{active?.title ?? project.data.title}</h2>
            {active && <p className="truncate text-xs text-muted">Started {formatDate(active.created_at)}</p>}
          </div>
          <Button variant="ghost" size="icon" className="xl:hidden" aria-label="Show sources and status" onClick={() => setDetailsOpen(true)}>
            <Info className="size-5" />
          </Button>
        </header>

        {sessions.loading && !sessions.data ? (
          <div role="status" aria-label="Loading sessions" className="space-y-3 p-6">
            <Skeleton className="h-10 w-1/2" />
          </div>
        ) : active ? (
          <ChatPanel
            key={active.id}
            sessionId={active.id}
            onActivity={() => {
              bumpActive();
              setAnswers((n) => n + 1);
            }}
            readyDocuments={documents.documents.filter((d) => d.status === "READY").length}
          />
        ) : sessions.error && !sessions.data ? (
          <div className="p-6">
            <ErrorState message={sessions.error} onRetry={() => void sessions.reload()} />
          </div>
        ) : (
          <div className="flex flex-1 items-center justify-center p-6">
            <EmptyState
              icon={MessagesSquare}
              title="Start your first session"
              description="A session is one thread of questions inside this project. Open one to start writing."
              action={
                <Button onClick={() => void createSession()} loading={creating}>
                  {!creating && <Plus className="size-4" aria-hidden />}
                  New session
                </Button>
              }
            />
          </div>
        )}
      </section>

      <aside className="hidden w-80 shrink-0 border-l border-line xl:block" aria-label="Sources, documents and status">
        <RightPanel documents={documents} projectId={projectId} refreshKey={answers} />
      </aside>
      <Drawer open={detailsOpen} onOpenChange={setDetailsOpen} title="Sources, documents and status" side="right" className="max-w-sm">
        <RightPanel documents={documents} projectId={projectId} refreshKey={answers} />
      </Drawer>
    </div>
  );
}
