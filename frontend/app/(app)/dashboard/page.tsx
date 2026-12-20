import type { Metadata } from "next";

import { ProjectsView } from "@/components/projects/projects-view";

export const metadata: Metadata = { title: "Dashboard" };

export default function DashboardPage() {
  return <ProjectsView variant="dashboard" />;
}
