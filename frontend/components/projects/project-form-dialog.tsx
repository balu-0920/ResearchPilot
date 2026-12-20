"use client";

import { useEffect, useState, type FormEvent } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { TextAreaField, TextField } from "@/components/ui/field";
import { Modal } from "@/components/ui/modal";
import { api, ApiError } from "@/lib/api";
import type { Project } from "@/types";

interface Props {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** When set, the dialog edits this project; otherwise it creates one. */
  project?: Project | null;
  onSaved: (project: Project) => void;
}

export function ProjectFormDialog({ open, onOpenChange, project, onSaved }: Props) {
  const editing = Boolean(project);
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [errors, setErrors] = useState<{ title?: string; description?: string; form?: string }>({});
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (open) {
      setTitle(project?.title ?? "");
      setDescription(project?.description ?? "");
      setErrors({});
      setSaving(false);
    }
  }, [open, project]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const t = title.trim();
    const found: typeof errors = {};
    if (!t) found.title = "Give the project a title.";
    else if (t.length > 120) found.title = "Use 120 characters or fewer.";
    if (description.length > 2000) found.description = "Use 2,000 characters or fewer.";
    setErrors(found);
    if (Object.keys(found).length) return;

    setSaving(true);
    try {
      const saved = project
        ? await api.updateProject(project.id, { title: t, description: description.trim() })
        : await api.createProject({ title: t, description: description.trim() });
      toast.success(editing ? "Project updated" : "Project created");
      onOpenChange(false);
      onSaved(saved);
    } catch (err) {
      setErrors({ form: err instanceof ApiError ? err.message : "Couldn't save the project. Try again." });
      setSaving(false);
    }
  }

  return (
    <Modal
      open={open}
      onOpenChange={onOpenChange}
      title={editing ? "Rename project" : "New research project"}
      description={editing ? "Update the title or description." : "A project holds the sessions and material for one line of research."}
    >
      <form onSubmit={onSubmit} noValidate className="space-y-4">
        {errors.form && (
          <div role="alert" className="rounded-md border border-danger/30 bg-danger-soft px-3 py-2 text-sm text-danger">
            {errors.form}
          </div>
        )}
        <TextField label="Title" value={title} onChange={(e) => setTitle(e.target.value)} error={errors.title} autoFocus maxLength={200} />
        <TextAreaField
          label="Description"
          hint="Optional. What are you trying to find out?"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          error={errors.description}
        />
        <div className="flex justify-end gap-2 pt-2">
          <Button variant="secondary" onClick={() => onOpenChange(false)} disabled={saving}>
            Cancel
          </Button>
          <Button type="submit" loading={saving}>
            {editing ? "Save changes" : "Create project"}
          </Button>
        </div>
      </form>
    </Modal>
  );
}
