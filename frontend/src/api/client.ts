import type {
  ChatMessageResponse,
  HealthResponse,
  MetaResponse,
  ThreadCreateResponse,
  ThreadDetailResponse,
  ThreadListResponse,
} from "./types";
import { ApiError } from "./types";

const SESSION_STORAGE_KEY = "mf_faq_anon_session_id";
const UUID_V4_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

/** Per-thread in-flight map so Thread 1 can load while Thread 2 submits. */
const isLoadingByThreadId = new Map<string, boolean>();
const loadingListeners = new Set<() => void>();

function notifyLoadingListeners(): void {
  for (const listener of loadingListeners) {
    listener();
  }
}

export function subscribeLoading(listener: () => void): () => void {
  loadingListeners.add(listener);
  return () => {
    loadingListeners.delete(listener);
  };
}

export function getIsLoadingByThreadId(): ReadonlyMap<string, boolean> {
  return isLoadingByThreadId;
}

export function isThreadLoading(threadId: string): boolean {
  return isLoadingByThreadId.get(threadId) === true;
}

function setThreadLoading(threadId: string, loading: boolean): void {
  if (loading) {
    isLoadingByThreadId.set(threadId, true);
  } else {
    isLoadingByThreadId.delete(threadId);
  }
  notifyLoadingListeners();
}

function createUuidV4(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  // Fallback for older browsers: RFC4122 v4 from getRandomValues.
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

/** Generate and persist an anonymous UUIDv4 session id in localStorage. */
export function getOrCreateSessionId(): string {
  try {
    const existing = localStorage.getItem(SESSION_STORAGE_KEY);
    if (existing && UUID_V4_RE.test(existing)) {
      return existing;
    }
  } catch {
    // localStorage may be unavailable (private mode quirks); fall through.
  }
  const sessionId = createUuidV4();
  try {
    localStorage.setItem(SESSION_STORAGE_KEY, sessionId);
  } catch {
    // Keep in-memory session for this page load if storage write fails.
  }
  return sessionId;
}

async function parseError(response: Response): Promise<ApiError> {
  let detail = `Request failed (${response.status})`;
  try {
    const data: unknown = await response.json();
    if (data && typeof data === "object" && "detail" in data) {
      const raw = (data as { detail: unknown }).detail;
      if (typeof raw === "string") {
        detail = raw;
      } else if (Array.isArray(raw)) {
        detail = raw
          .map((item) =>
            item && typeof item === "object" && "msg" in item
              ? String((item as { msg: unknown }).msg)
              : JSON.stringify(item),
          )
          .join("; ");
      }
    }
  } catch {
    // Keep default detail.
  }
  return new ApiError(response.status, detail);
}

async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
  options: { session?: boolean } = { session: true },
): Promise<T> {
  const headers = new Headers(init.headers);
  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json");
  }
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (options.session !== false) {
    headers.set("X-Session-ID", getOrCreateSessionId());
  }

  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
  });

  if (!response.ok) {
    throw await parseError(response);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/api/health", {}, { session: false });
}

export async function fetchMeta(): Promise<MetaResponse> {
  return apiFetch<MetaResponse>("/api/meta", {}, { session: false });
}

export async function listThreads(): Promise<ThreadListResponse> {
  return apiFetch<ThreadListResponse>("/api/threads");
}

export async function createThread(): Promise<ThreadCreateResponse> {
  return apiFetch<ThreadCreateResponse>("/api/threads", { method: "POST" });
}

export async function getThread(threadId: string): Promise<ThreadDetailResponse> {
  return apiFetch<ThreadDetailResponse>(`/api/threads/${threadId}`);
}

export async function deleteThread(threadId: string): Promise<void> {
  await apiFetch<void>(`/api/threads/${threadId}`, { method: "DELETE" });
}

/**
 * Send a message for a thread. Tracks per-thread loading independently so the
 * user can switch threads and ask another question at the same time.
 */
export async function sendMessage(
  threadId: string,
  message: string,
): Promise<ChatMessageResponse> {
  setThreadLoading(threadId, true);
  try {
    return await apiFetch<ChatMessageResponse>(
      `/api/threads/${threadId}/messages`,
      {
        method: "POST",
        body: JSON.stringify({ message }),
      },
    );
  } finally {
    setThreadLoading(threadId, false);
  }
}
