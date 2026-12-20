"use client";

import { useAuth } from "@/hooks/use-auth";
import { formatDate } from "@/lib/utils";

export default function SettingsPage() {
  const { user } = useAuth();
  return (
    <div>
      <h1 className="font-serif text-4xl font-medium tracking-tight">Settings</h1>
      <p className="mt-2 text-sm text-muted">Account preferences will live here.</p>

      <section aria-labelledby="account-heading" className="mt-8 max-w-xl rounded-xl border border-line bg-surface p-6">
        <h2 id="account-heading" className="font-serif text-xl font-medium">Account</h2>
        <dl className="mt-4 grid grid-cols-[7rem_1fr] gap-y-3 text-sm">
          <dt className="text-muted">Name</dt>
          <dd>{user?.name}</dd>
          <dt className="text-muted">Email</dt>
          <dd className="break-all">{user?.email}</dd>
          <dt className="text-muted">Member since</dt>
          <dd>{user ? formatDate(user.created_at) : ""}</dd>
        </dl>
        <p className="mt-6 border-t border-line pt-4 text-sm text-muted">Editing your profile and password isn&apos;t available yet.</p>
      </section>
    </div>
  );
}
