"use client";

import { Menu } from "lucide-react";
import { useState, type ReactNode } from "react";

import { Logo } from "@/components/brand/logo";
import { Sidebar } from "@/components/layout/sidebar";
import { Drawer } from "@/components/ui/drawer";

export function AppShell({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="min-h-screen lg:pl-64">
      <aside className="fixed inset-y-0 left-0 hidden w-64 lg:block">
        <Sidebar />
      </aside>

      <header className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b border-line bg-surface px-4 lg:hidden">
        <button type="button" aria-label="Open navigation" onClick={() => setOpen(true)} className="-ml-1 rounded-md p-2 hover:bg-paper">
          <Menu className="size-5" />
        </button>
        <Logo />
      </header>
      <Drawer open={open} onOpenChange={setOpen} title="Navigation">
        <Sidebar onNavigate={() => setOpen(false)} />
      </Drawer>

      <main className="mx-auto w-full max-w-6xl px-5 py-8 sm:px-8 lg:py-12">{children}</main>
    </div>
  );
}
