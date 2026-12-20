"use client";

import { FlaskConical, Plus } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { toast } from "sonner";

import { ProjectCard, ProjectCardSkeleton } from "@/components/projects/project-card";
import { ProjectFormDialog } from "@/components/projects/project-form-dialog";
import { Button } from "@/components/ui/button";
import { ConfirmDialog } from "@/components/ui/confirm-dialog";
import { EmptyState } from "@/components/ui/empty-state";
import { ErrorState } from "@/components/ui/error-state";
import { useAuth } from "@/hooks/use-auth";
import { useFetch } from "@/hooks/use-fetch";
import { api, ApiError } from "@/lib/api";
import { firstName } from "@/lib/utils";
import type { Project } from "@/types";

const DASHBOARD_LIMIT = 6;

export function ProjectsView({ variant }: { variant: "dashboard" | "all" }) {
  const { user } = useAuth();
  const { data, loading, error, reload, setData } = useFetch(() => api.listProjects(), "projects");
  const [formOpen, setFormOpen] = useState(false);
  const [editing, setEditing] = useState<Project | null>(null);
  const [deleting, setDeleting] = useState<Project | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);

  const projects = data ?? [];
  const shown = variant === "dashboard" ? projects.slice(0, DASHBOARD_LIMIT) : projects;

  function openCreate() {
    setEditing(null);
    setFormOpen(true);
  }

  // Created and edited projects both become the most recently updated.
  function onSaved(p: Project) {
    setData((prev) => [p, ...(prev ?? []).filter((x) => x.id !== p.id)]);
  }

  async function confirmDelete() {
    if (!deleting) return;
    setDeleteBusy(true);
    try {
      await api.deleteProject(deleting.id);
      const id = deleting.id;
      setData((prev) => (prev ?? []).filter((x) => x.id !== id));
      toast.success("Project deleted");
      setDeleting(null);
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : "Couldn't delete the project.");
    } finally {
      setDeleteBusy(false);
    }
  }

  const heading =
    variant === "dashboard" ? `Welcome back, ${user ? firstName(user.name) : ""}` : "Projects";
  const sub =
    variant === "dashboard"
      ? "Pick up a project or start a new line of research."
      : "Every research project you have, most recently updated first.";

  return (
    <div>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-serif text-4xl font-medium tracking-tight">{heading}</h1>
          <p className="mt-2 text-sm text-muted">{sub}</p>
        </div>
        <Button onClick={openCreate}>
          <Plus className="size-4" aria-hidden />
          New research project
        </Button>
      </div>

      <section aria-label="Research projects" className="mt-10">
        {variant === "dashboard" && !loading && !error && projects.length > 0 && (
          <h2 className="mb-4 font-serif text-xl font-medium">Recent projects</h2>
        )}

        {loading && !data ? (
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3" role="status" aria-label="Loading projects">
            <ProjectCardSkeleton />
            <ProjectCardSkeleton />
            <ProjectCardSkeleton />
          </div>
        ) : error && !data ? (
          <ErrorState message={error} onRetry={() => void reload()} />
        ) : projects.length === 0 ? (
          <EmptyState
            icon={FlaskConical}
            title="No research projects yet"
            description="Create a project for the topic you're investigating. Inside it you can open sessions to work through your questions."
            action={
              <Button onClick={openCreate}>
                <Plus className="size-4" aria-hidden />
                New research project
              </Button>
            }
          />
        ) : (
          <>
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              {shown.map((p) => (
                <ProjectCard
                  key={p.id}
                  project={p}
                  onRename={(proj) => {
                    setEditing(proj);
                    setFormOpen(true);
                  }}
                  onDelete={setDeleting}
                />
              ))}
            </div>
            {variant === "dashboard" && projects.length > DASHBOARD_LIMIT && (
              <p className="mt-6 text-sm">
                <Link href="/projects" className="font-medium text-accent underline underline-offset-4">
                  View all {projects.length} projects
                </Link>
              </p>
            )}
          </>
        )}
      </section>

      <ProjectFormDialog open={formOpen} onOpenChange={setFormOpen} project={editing} onSaved={onSaved} />
      <ConfirmDialog
        open={deleting !== null}
        onOpenChange={(o) => !o && !deleteBusy && setDeleting(null)}
        title="Delete this project?"
        description={`“${deleting?.title ?? ""}” and all of its sessions and messages will be permanently deleted. This can't be undone.`}
        confirmLabel="Delete project"
        loading={deleteBusy}
        onConfirm={() => void confirmDelete()}
      />
    </div>
  );
}
