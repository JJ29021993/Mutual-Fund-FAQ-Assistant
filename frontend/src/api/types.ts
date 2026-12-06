export type ResponseType =
  | "answer"
  | "refusal"
  | "factsheet_redirect"
  | "out_of_scope"
  | "pii_blocked"
  | "clarification";

export interface SchemeSummary {
  scheme_slug: string;
  scheme_name: string;
  amc: string;
  category: string;
}

export interface MetaResponse {
  disclaimer: string;
  welcome_message: string;
  starter_questions: [string, string, string] | string[];
  schemes: SchemeSummary[];
}

export interface HealthResponse {
  status: string;
  corpus_chunk_count: number;
  corpus_snapshot_date: string;
}

export interface ThreadCreateResponse {
  thread_id: string;
  session_id: string;
  title: string;
  active_scheme_slug: string | null;
  active_amc: string | null;
  created_at: string;
  updated_at: string;
  welcome_message: string;
  starter_questions: string[];
  disclaimer: string;
}

export interface ThreadSummary {
  thread_id: string;
  title: string;
  active_scheme_slug: string | null;
  active_amc: string | null;
  created_at: string;
  updated_at: string;
}

export interface ThreadListResponse {
  threads: ThreadSummary[];
}

export interface MessageOut {
  message_id: string;
  role: "user" | "assistant" | string;
  body: string;
  citation_url: string | null;
  citation_label: string | null;
  last_updated: string | null;
  response_type: ResponseType | null;
  created_at: string;
}

export interface ThreadDetailResponse {
  thread_id: string;
  title: string;
  active_scheme_slug: string | null;
  active_amc: string | null;
  created_at: string;
  updated_at: string;
  messages: MessageOut[];
}

export interface ChatMessageResponse {
  thread_id: string;
  user_message_id: string | null;
  assistant_message_id: string | null;
  body: string;
  citation_url: string;
  citation_label: string | null;
  last_updated: string;
  response_type: ResponseType;
  active_scheme_slug: string | null;
  active_amc: string | null;
  title: string;
  persisted: boolean;
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}
