import type { ReactNode } from "react";

import { Logo } from "@/components/brand/logo";

export function AuthShell({ title, subtitle, children, footer }: { title: string; subtitle: string; children: ReactNode; footer: ReactNode }) {
  return (
    <div className="grid min-h-screen lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
      <aside className="relative hidden flex-col justify-between bg-deep p-12 text-deep-text lg:flex">
        <Logo light />
        <div className="max-w-md">
          <p className="font-serif text-4xl font-light leading-tight text-white">Research you can trace back to its sources.</p>
          <p className="mt-5 text-sm leading-relaxed">
            Keep each line of inquiry in its own project, split the work into sessions, and keep every question where you can find it again.
          </p>
        </div>
        <p className="text-xs text-deep-text/70">Your projects are private to your account.</p>
      </aside>
      <main className="flex items-center justify-center px-6 py-12">
        <div className="w-full max-w-sm">
          <Logo className="mb-10 lg:hidden" />
          <h1 className="font-serif text-4xl font-medium tracking-tight">{title}</h1>
          <p className="mt-2 text-sm text-muted">{subtitle}</p>
          <div className="mt-8">{children}</div>
          <p className="mt-8 text-sm text-muted">{footer}</p>
        </div>
      </main>
    </div>
  );
}
