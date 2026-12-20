import { cn } from "@/lib/utils";

export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" aria-hidden className={cn("size-8", className)}>
      <rect width="32" height="32" rx="8" fill="#0e6b5e" />
      <path d="M16 5l5 11-5 11-5-11z" fill="#f3f5f4" />
      <circle cx="16" cy="16" r="2.2" fill="#0e6b5e" />
    </svg>
  );
}

export function Logo({ className, light = false }: { className?: string; light?: boolean }) {
  return (
    <span className={cn("inline-flex items-center gap-2.5", className)}>
      <LogoMark />
      <span className={cn("font-serif text-xl font-medium tracking-tight", light ? "text-white" : "text-ink")}>ResearchPilot</span>
    </span>
  );
}
