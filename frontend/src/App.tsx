import { useCallback, useEffect, useMemo, useState } from "react";
import {
  createThread,
  deleteThread,
  fetchMeta,
  getIsLoadingByThreadId,
  getOrCreateSessionId,
  getThread,
  listThreads,
  sendMessage,
  subscribeLoading,
} from "./api/client";
import type { MessageOut, MetaResponse, ThreadSummary } from "./api/types";
import { ApiError } from "./api/types";
import { ChatWindow } from "./components/ChatWindow";
import { DisclaimerBanner } from "./components/DisclaimerBanner";
import { ThreadSidebar } from "./components/ThreadSidebar";

const FALLBACK_DISCLAIMER = "Facts-only. No investment advice.";
const FALLBACK_WELCOME =
  "Welcome to the Mutual Fund FAQ Assistant. Ask factual, verifiable questions about supported HDFC Mutual Fund and Quantum Mutual Fund Direct Growth schemes, or how to download mutual fund statements and capital gains reports.";
const FALLBACK_STARTERS = [
  "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
  "What is the lock-in period for Quantum ELSS Tax Saver Fund Direct Growth?",
  "How can I download my mutual fund statement or capital gains report?",
];

function nowIso(): string {
  return new Date().toISOString();
}

function makeLocalId(prefix: string): string {
  return `${prefix}_${crypto.randomUUID()}`;
}

function sortThreads(threads: ThreadSummary[]): ThreadSummary[] {
  return [...threads].sort((a, b) =>
    a.updated_at < b.updated_at ? 1 : a.updated_at > b.updated_at ? -1 : 0,
  );
}

export default function App() {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [messagesByThreadId, setMessagesByThreadId] = useState<
    Record<string, MessageOut[]>
  >({});
  const [titleByThreadId, setTitleByThreadId] = useState<Record<string, string>>(
    {},
  );
  const [loadingMap, setLoadingMap] = useState<ReadonlyMap<string, boolean>>(
    () => new Map(getIsLoadingByThreadId()),
  );
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [bootstrapping, setBootstrapping] = useState(true);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getOrCreateSessionId();
    return subscribeLoading(() => {
      setLoadingMap(new Map(getIsLoadingByThreadId()));
    });
  }, []);

  const upsertThreadSummary = useCallback((summary: ThreadSummary) => {
    setThreads((prev) =>
      sortThreads([
        summary,
        ...prev.filter((item) => item.thread_id !== summary.thread_id),
      ]),
    );
    setTitleByThreadId((prev) => ({
      ...prev,
      [summary.thread_id]: summary.title,
    }));
  }, []);

  const loadThreadDetail = useCallback(async (threadId: string) => {
    const detail = await getThread(threadId);
    setMessagesByThreadId((prev) => ({
      ...prev,
      [threadId]: detail.messages,
    }));
    setTitleByThreadId((prev) => ({
      ...prev,
      [threadId]: detail.title,
    }));
    upsertThreadSummary({
      thread_id: detail.thread_id,
      title: detail.title,
      active_scheme_slug: detail.active_scheme_slug,
      active_amc: detail.active_amc,
      created_at: detail.created_at,
      updated_at: detail.updated_at,
    });
  }, [upsertThreadSummary]);

  const handleNewChat = useCallback(async () => {
    setCreating(true);
    setError(null);
    try {
      const created = await createThread();
      const summary: ThreadSummary = {
        thread_id: created.thread_id,
        title: created.title,
        active_scheme_slug: created.active_scheme_slug,
        active_amc: created.active_amc,
        created_at: created.created_at,
        updated_at: created.updated_at,
      };
      upsertThreadSummary(summary);
      setMessagesByThreadId((prev) => ({
        ...prev,
        [created.thread_id]: [],
      }));
      setActiveThreadId(created.thread_id);
      setSidebarOpen(false);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : "Could not create a new chat thread.",
      );
    } finally {
      setCreating(false);
    }
  }, [upsertThreadSummary]);

  useEffect(() => {
    const controller = new AbortController();

    async function bootstrap() {
      setBootstrapping(true);
      setError(null);
      try {
        const [metaResponse, threadList] = await Promise.all([
          fetchMeta(),
          listThreads(),
        ]);
        if (controller.signal.aborted) return;

        setMeta(metaResponse);
        const sorted = sortThreads(threadList.threads);
        setThreads(sorted);
        setTitleByThreadId(
          Object.fromEntries(sorted.map((t) => [t.thread_id, t.title])),
        );

        if (sorted.length === 0) {
          const created = await createThread();
          if (controller.signal.aborted) return;
          const summary: ThreadSummary = {
            thread_id: created.thread_id,
            title: created.title,
            active_scheme_slug: created.active_scheme_slug,
            active_amc: created.active_amc,
            created_at: created.created_at,
            updated_at: created.updated_at,
          };
          setThreads([summary]);
          setMessagesByThreadId({ [created.thread_id]: [] });
          setTitleByThreadId({ [created.thread_id]: created.title });
          setActiveThreadId(created.thread_id);
        } else {
          const firstId = sorted[0].thread_id;
          setActiveThreadId(firstId);
          await loadThreadDetail(firstId);
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(
            err instanceof ApiError
              ? err.detail
              : "Unable to reach the FAQ API. Is the backend running on port 8000?",
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setBootstrapping(false);
        }
      }
    }

    void bootstrap();
    return () => {
      controller.abort();
    };
  }, [loadThreadDetail]);

  const handleSelectThread = useCallback(
    async (threadId: string) => {
      setActiveThreadId(threadId);
      setError(null);
      if (messagesByThreadId[threadId] !== undefined) {
        return;
      }
      try {
        await loadThreadDetail(threadId);
      } catch (err) {
        setError(
          err instanceof ApiError
            ? err.detail
            : "Could not load that conversation.",
        );
      }
    },
    [loadThreadDetail, messagesByThreadId],
  );

  const handleDeleteThread = useCallback(
    async (threadId: string) => {
      setError(null);
      try {
        await deleteThread(threadId);
        const remaining = threads.filter((t) => t.thread_id !== threadId);
        setThreads(remaining);
        setMessagesByThreadId((prev) => {
          const next = { ...prev };
          delete next[threadId];
          return next;
        });
        setTitleByThreadId((prev) => {
          const next = { ...prev };
          delete next[threadId];
          return next;
        });

        if (activeThreadId === threadId) {
          if (remaining.length > 0) {
            const nextId = remaining[0].thread_id;
            setActiveThreadId(nextId);
            if (messagesByThreadId[nextId] === undefined) {
              await loadThreadDetail(nextId);
            }
          } else {
            await handleNewChat();
          }
        }
      } catch (err) {
        setError(
          err instanceof ApiError
            ? err.detail
            : "Could not delete that thread.",
        );
      }
    },
    [
      activeThreadId,
      handleNewChat,
      loadThreadDetail,
      messagesByThreadId,
      threads,
    ],
  );

  const handleSend = useCallback(
    async (message: string) => {
      if (!activeThreadId) return;
      const threadId = activeThreadId;
      const createdAt = nowIso();
      const optimisticUser: MessageOut = {
        message_id: makeLocalId("local_user"),
        role: "user",
        body: message,
        citation_url: null,
        citation_label: null,
        last_updated: null,
        response_type: null,
        created_at: createdAt,
      };

      setMessagesByThreadId((prev) => ({
        ...prev,
        [threadId]: [...(prev[threadId] ?? []), optimisticUser],
      }));
      setError(null);

      try {
        const response = await sendMessage(threadId, message);
        const assistant: MessageOut = {
          message_id:
            response.assistant_message_id ?? makeLocalId("local_assistant"),
          role: "assistant",
          body: response.body,
          citation_url: response.citation_url,
          citation_label: response.citation_label,
          last_updated: response.last_updated,
          response_type: response.response_type,
          created_at: nowIso(),
        };

        setMessagesByThreadId((prev) => {
          const current = prev[threadId] ?? [];
          const withoutOptimistic = current.filter(
            (item) => item.message_id !== optimisticUser.message_id,
          );
          const nextMessages: MessageOut[] = [...withoutOptimistic];

          // PII-blocked turns are not persisted; keep the local user bubble for UX.
          if (response.persisted && response.user_message_id) {
            nextMessages.push({
              ...optimisticUser,
              message_id: response.user_message_id,
            });
          } else if (!response.persisted) {
            nextMessages.push(optimisticUser);
          } else {
            nextMessages.push(optimisticUser);
          }

          nextMessages.push(assistant);
          return { ...prev, [threadId]: nextMessages };
        });

        upsertThreadSummary({
          thread_id: threadId,
          title: response.title,
          active_scheme_slug: response.active_scheme_slug,
          active_amc: response.active_amc,
          created_at:
            threads.find((t) => t.thread_id === threadId)?.created_at ??
            createdAt,
          updated_at: nowIso(),
        });
      } catch (err) {
        setMessagesByThreadId((prev) => ({
          ...prev,
          [threadId]: (prev[threadId] ?? []).filter(
            (item) => item.message_id !== optimisticUser.message_id,
          ),
        }));
        setError(
          err instanceof ApiError
            ? err.detail
            : "Failed to send message. Please try again.",
        );
      }
    },
    [activeThreadId, threads, upsertThreadSummary],
  );

  const disclaimer = meta?.disclaimer ?? FALLBACK_DISCLAIMER;
  const welcomeMessage = meta?.welcome_message ?? FALLBACK_WELCOME;
  const starterQuestions = useMemo(
    () =>
      meta?.starter_questions?.length
        ? [...meta.starter_questions]
        : FALLBACK_STARTERS,
    [meta],
  );

  const activeMessages = activeThreadId
    ? (messagesByThreadId[activeThreadId] ?? [])
    : [];
  const activeTitle = activeThreadId
    ? (titleByThreadId[activeThreadId] ?? "New chat")
    : "Mutual Fund FAQ Assistant";
  const activeLoading = activeThreadId
    ? loadingMap.get(activeThreadId) === true
    : false;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <DisclaimerBanner disclaimer={disclaimer} />

      <div className="mx-auto flex min-h-0 w-full max-w-[1400px] flex-1 overflow-hidden">
        <ThreadSidebar
          threads={threads}
          activeThreadId={activeThreadId}
          loadingByThreadId={loadingMap}
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          onNewChat={() => {
            void handleNewChat();
          }}
          onSelectThread={(threadId) => {
            void handleSelectThread(threadId);
          }}
          onDeleteThread={(threadId) => {
            void handleDeleteThread(threadId);
          }}
          creating={creating}
        />

        <main className="flex min-h-0 min-w-0 flex-1 flex-col bg-surface-low">
          {error ? (
            <div
              className="border-b border-privacy/20 bg-privacy-bg px-4 py-2 text-sm text-privacy"
              role="alert"
            >
              {error}
            </div>
          ) : null}

          {bootstrapping || !activeThreadId ? (
            <div className="flex flex-1 items-center justify-center px-4 text-sm text-on-surface-variant">
              {bootstrapping
                ? "Starting anonymous session…"
                : "Create a chat to begin."}
            </div>
          ) : (
            <ChatWindow
              title={activeTitle}
              disclaimer={disclaimer}
              welcomeMessage={welcomeMessage}
              starterQuestions={starterQuestions}
              messages={activeMessages}
              loading={activeLoading}
              onSend={handleSend}
              onOpenSidebar={() => setSidebarOpen(true)}
            />
          )}
        </main>
      </div>
    </div>
  );
}
