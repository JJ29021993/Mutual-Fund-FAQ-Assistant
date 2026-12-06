import type { ThreadSummary } from "../api/types";

interface ThreadSidebarProps {
  threads: ThreadSummary[];
  activeThreadId: string | null;
  loadingByThreadId: ReadonlyMap<string, boolean>;
  open: boolean;
  onClose: () => void;
  onNewChat: () => void;
  onSelectThread: (threadId: string) => void;
  onDeleteThread: (threadId: string) => void;
  creating: boolean;
}

export function ThreadSidebar({
  threads,
  activeThreadId,
  loadingByThreadId,
  open,
  onClose,
  onNewChat,
  onSelectThread,
  onDeleteThread,
  creating,
}: ThreadSidebarProps) {
  return (
    <>
      <div
        className={`fixed inset-0 z-30 bg-on-surface/35 transition-opacity md:hidden ${
          open ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
        onClick={onClose}
        aria-hidden={!open}
      />

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[min(17.5rem,88vw)] flex-col justify-between border-r border-outline-variant bg-panel p-4 pt-[3.5rem] shadow-xl transition-transform md:static md:z-0 md:h-full md:w-[280px] md:shrink-0 md:pt-4 md:shadow-none ${
          open ? "translate-x-0" : "-translate-x-full md:translate-x-0"
        }`}
        aria-label="Conversation threads"
      >
        <div className="flex min-h-0 flex-col gap-5">
          <button
            type="button"
            onClick={onNewChat}
            disabled={creating}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-primary-container px-4 py-2.5 text-[13px] font-semibold text-on-primary transition hover:bg-primary disabled:cursor-not-allowed disabled:opacity-60"
          >
            <span aria-hidden="true" className="text-base leading-none">
              +
            </span>
            New Chat
          </button>

          <div className="flex min-h-0 flex-col gap-2">
            <p className="px-2 text-[11px] font-medium tracking-wide text-outline">
              Recent threads
            </p>
            <div className="min-h-0 flex-1 overflow-y-auto">
              {threads.length === 0 ? (
                <p className="px-2 py-4 text-[13px] text-on-surface-variant">
                  No chats yet.
                </p>
              ) : (
                <nav aria-label="Recent threads" className="flex flex-col gap-1">
                  {threads.map((thread) => {
                    const active = thread.thread_id === activeThreadId;
                    const loading =
                      loadingByThreadId.get(thread.thread_id) === true;
                    return (
                      <div
                        key={thread.thread_id}
                        className={`group relative flex items-center justify-between rounded-lg px-3 py-2.5 transition-colors ${
                          active
                            ? "bg-surface-low text-primary"
                            : "text-on-surface-variant hover:bg-surface-container hover:text-on-surface"
                        }`}
                      >
                        {active ? (
                          <span
                            className="absolute bottom-2 left-0 top-2 w-1 rounded-r bg-primary"
                            aria-hidden="true"
                          />
                        ) : null}
                        <button
                          type="button"
                          onClick={() => {
                            onSelectThread(thread.thread_id);
                            onClose();
                          }}
                          className="flex min-w-0 flex-1 items-center gap-2.5 pl-1.5 text-left"
                        >
                          {loading ? (
                            <span
                              className="inline-block h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 border-primary/30 border-t-primary"
                              aria-label="Generating response"
                            />
                          ) : (
                            <span
                              className={`h-2 w-2 shrink-0 rounded-full ${
                                active ? "bg-primary" : "bg-outline-variant"
                              }`}
                              aria-hidden="true"
                            />
                          )}
                          <span className="min-w-0">
                            <span
                              className={`block truncate text-[13px] ${
                                active
                                  ? "font-semibold text-primary"
                                  : "font-medium"
                              }`}
                            >
                              {thread.title || "New chat"}
                            </span>
                            {thread.active_amc ? (
                              <span className="mt-0.5 block truncate text-[11px] text-outline">
                                {thread.active_amc}
                              </span>
                            ) : null}
                          </span>
                        </button>
                        <button
                          type="button"
                          title="Delete thread"
                          aria-label={`Delete thread ${thread.title}`}
                          onClick={(event) => {
                            event.stopPropagation();
                            onDeleteThread(thread.thread_id);
                          }}
                          className="rounded p-0.5 text-on-surface-variant opacity-0 transition hover:text-error group-hover:opacity-100 focus:opacity-100"
                        >
                          ×
                        </button>
                      </div>
                    );
                  })}
                </nav>
              )}
            </div>
          </div>
        </div>

        <div className="border-t border-outline-variant/60 px-2 pt-4">
          <p className="text-[11px] font-medium text-outline">
            Facts-only compliance history
          </p>
        </div>
      </aside>
    </>
  );
}
