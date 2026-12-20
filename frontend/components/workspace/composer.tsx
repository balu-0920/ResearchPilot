"use client";

import { SendHorizontal } from "lucide-react";
import { useRef, useState, type FormEvent, type KeyboardEvent } from "react";

import { Button } from "@/components/ui/button";

const MAX = 4000;

export function Composer({
  onSend,
  disabled,
}: {
  onSend: (content: string) => Promise<boolean>;
  disabled?: boolean;
}) {
  const [value, setValue] = useState("");
  const [sending, setSending] = useState(false);
  const ref = useRef<HTMLTextAreaElement>(null);
  const trimmed = value.trim();
  const tooLong = value.length > MAX;

  function resize() {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }

  async function submit(e?: FormEvent) {
    e?.preventDefault();
    if (!trimmed || tooLong || sending || disabled) return;
    const content = trimmed;
    setValue("");
    requestAnimationFrame(resize);
    setSending(true);
    const ok = await onSend(content);
    setSending(false);
    if (!ok) {
      setValue(content); // restore so nothing is lost
      requestAnimationFrame(resize);
    }
    ref.current?.focus();
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void submit();
    }
  }

  return (
    <form onSubmit={submit} className="border-t border-line bg-surface px-4 py-3 sm:px-6">
      <div className="mx-auto max-w-3xl">
        <div className="mb-2 flex items-center gap-2">
          <span className="text-xs font-medium text-muted">Research mode</span>
          <span className="rounded-full border border-line bg-paper px-2.5 py-0.5 text-xs font-medium" data-testid="research-mode">
            Automatic
          </span>
        </div>
        <div className="flex items-end gap-2 rounded-xl border border-line bg-paper/50 p-2 focus-within:border-accent focus-within:bg-surface">
          <label htmlFor="composer" className="sr-only">
            Message
          </label>
          <textarea
            id="composer"
            ref={ref}
            rows={1}
            value={value}
            disabled={disabled}
            onChange={(e) => {
              setValue(e.target.value);
              resize();
            }}
            onKeyDown={onKeyDown}
            placeholder="Write a research question or note"
            aria-invalid={tooLong || undefined}
            aria-describedby="composer-help"
            className="max-h-44 min-h-9 flex-1 resize-none bg-transparent px-2 py-1.5 text-[15px] outline-none placeholder:text-muted/70"
          />
          <Button type="submit" size="icon" className="size-9" aria-label="Send message" disabled={!trimmed || tooLong || disabled} loading={sending}>
            {!sending && <SendHorizontal className="size-4" />}
          </Button>
        </div>
        <p id="composer-help" className={`mt-1.5 px-1 text-xs ${tooLong ? "font-medium text-danger" : "text-muted"}`}>
          {tooLong ? `Messages can be up to ${MAX.toLocaleString()} characters (${value.length.toLocaleString()} now).` : "Enter to send, Shift+Enter for a new line."}
        </p>
      </div>
    </form>
  );
}
