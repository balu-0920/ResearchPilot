"use client";

import { useParams } from "next/navigation";

import { WorkspaceView } from "@/components/workspace/workspace-view";

export default function ProjectWorkspacePage() {
  const { projectId } = useParams<{ projectId: string }>();
  return <WorkspaceView projectId={projectId} />;
}
