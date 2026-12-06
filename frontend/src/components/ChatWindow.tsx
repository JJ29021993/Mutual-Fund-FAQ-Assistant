import {
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import type { MessageOut } from "../api/types";
import { MessageBubble } from "./MessageBubble";
import { WelcomeScreen } from "./WelcomeScreen";

interface ChatWindowProps {
  title: string;
  disclaimer: string;
  welcomeMessage: string;
  starterQuestions: string[];
  messages: MessageOut[];
  loading: boolean;
  onSend: (message: string) => Promise<void> | void;
  onOpenSidebar: () => void;
}

export function ChatWindow({
  title,
  disclaimer,
  welcomeMessage,
  starterQuestions,
  messages,
  loading,
  onSend,
  onOpenSidebar,
}: ChatWindowProps) {
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  const busy = loading || sending;
  const showWelcome = messages.length === 0;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busy]);

  async function submitMessage(raw: string) {
    const text = raw.trim();
    if (!text || busy) return;
    setSending(true);
    setDraft("");
    try {
      await onSend(text);
    } finally {
      setSending(false);
      inputRef.current?.focus();
    }
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    await submitMessage(draft);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submitMessage(draft);
    }
  }

  return (
    <section className="flex min-h-0 min-w-0 flex-1 flex-col bg-surface-low">
      <div className="shrink-0 border-b border-outline-variant/70 bg-surface-low/95 px-4 py-4 backdrop-blur sm:px-6">
        <div className="mx-auto flex max-w-3xl items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              className="rounded-lg border border-outline-variant px-2.5 py-1.5 text-xs font-medium text-on-surface md:hidden"
              onClick={onOpenSidebar}
              aria-label="Open thread list"
            >
              Threads
            </button>
            <h1 className="truncate font-display text-lg font-medium text-on-surface sm:text-[22px] sm:leading-7">
              {showWelcome
                ? "Mutual Fund FAQ Assistant"
                : title || "New chat"}
            </h1>
          </div>
          <span className="hidden shrink-0 rounded-full bg-surface-high px-2.5 py-1 text-[11px] font-medium text-on-surface-variant sm:inline">
            Direct Growth · Factual
          </span>
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        {showWelcome ? (
          <WelcomeScreen
            welcomeMessage={welcomeMessage}
            starterQuestions={starterQuestions}
            disabled={busy}
            onSelectQuestion={(question) => {
              void submitMessage(question);
            }}
          />
        ) : (
          <div className="mx-auto flex w-full max-w-3xl flex-col gap-6 px-4 py-6 sm:px-6">
            {messages.map((message) => (
              <MessageBubble key={message.message_id} message={message} />
            ))}
            {busy ? (
              <div className="flex justify-start">
                <div className="rounded-xl border border-outline-variant bg-panel px-4 py-3 text-sm text-on-surface-variant">
                  <span className="inline-flex items-center gap-2">
                    <span className="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-primary/30 border-t-primary" />
                    Looking up official sources…
                  </span>
                </div>
              </div>
            ) : null}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <div className="shrink-0 border-t border-outline-variant/70 bg-surface-low px-4 py-4 sm:px-6">
        <div className="mx-auto flex w-full max-w-3xl flex-col gap-2">
          <div className="flex items-center gap-1.5 px-1">
            <span
              className="text-[14px] text-on-surface-variant"
              aria-hidden="true"
            >
              ⓘ
            </span>
            <p className="text-[11px] font-medium text-on-surface-variant">
              {disclaimer}
            </p>
          </div>
          <form
            onSubmit={handleSubmit}
            className="flex items-end gap-2 rounded-xl border border-outline-variant bg-panel p-2 transition-colors focus-within:border-primary-container"
          >
            <label className="sr-only" htmlFor="chat-input">
              Ask a factual question
            </label>
            <textarea
              id="chat-input"
              ref={inputRef}
              rows={1}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleKeyDown}
              disabled={busy}
              placeholder="Ask a factual question…"
              className="max-h-36 min-h-[2.5rem] flex-1 resize-y border-0 bg-transparent px-3 py-2 text-sm leading-[22px] text-on-surface outline-none placeholder:text-outline disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={busy || !draft.trim()}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-primary-container px-4 py-2 text-[13px] font-semibold text-on-primary transition hover:bg-primary disabled:cursor-not-allowed disabled:opacity-50"
            >
              Send
            </button>
          </form>
        </div>
      </div>
    </section>
  );
}
