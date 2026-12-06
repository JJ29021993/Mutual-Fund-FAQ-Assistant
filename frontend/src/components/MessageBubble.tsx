import type { MessageOut, ResponseType } from "../api/types";

interface MessageBubbleProps {
  message: MessageOut;
}

const BADGE_COPY: Partial<Record<ResponseType, string>> = {
  refusal: "Advisory Refusal",
  factsheet_redirect: "Official Factsheet Link",
  pii_blocked: "Privacy Notice — Do not share personal IDs",
  out_of_scope: "Out of Scope",
  clarification: "Clarification Needed",
};

const BADGE_STYLES: Partial<Record<ResponseType, string>> = {
  refusal:
    "border border-error/20 bg-error-container/50 text-on-error-container",
  factsheet_redirect: "border border-factsheet/20 bg-factsheet-bg text-factsheet",
  pii_blocked: "border border-error/20 bg-privacy-bg text-privacy",
  out_of_scope: "border border-outline-variant bg-clarify-bg text-clarify",
  clarification: "border border-outline-variant bg-clarify-bg text-clarify",
};

function formatFooter(lastUpdated: string | null | undefined): string | null {
  if (!lastUpdated) return null;
  if (lastUpdated.startsWith("Last updated from sources:")) {
    return lastUpdated;
  }
  return `Last updated from sources: ${lastUpdated}`;
}

export function MessageBubble({ message }: MessageBubbleProps) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-xl rounded-br-sm bg-primary-container px-4 py-3 text-sm leading-[22px] text-on-primary sm:max-w-[75%]">
          {message.body}
        </div>
      </div>
    );
  }

  const responseType = message.response_type;
  const badge =
    responseType && responseType !== "answer" ? BADGE_COPY[responseType] : null;
  const badgeClass =
    responseType && responseType !== "answer"
      ? BADGE_STYLES[responseType]
      : undefined;
  const footer = formatFooter(message.last_updated);

  return (
    <div className="flex justify-start">
      <article className="flex max-w-[90%] flex-col gap-3.5 rounded-xl border border-outline-variant bg-panel p-5 sm:max-w-[85%]">
        {badge ? (
          <span
            className={`inline-flex w-fit items-center rounded-full px-2.5 py-1 text-[11px] font-medium tracking-wide ${badgeClass ?? "bg-clarify-bg text-clarify"}`}
          >
            {badge}
          </span>
        ) : null}

        <p className="whitespace-pre-wrap text-sm leading-[22px] text-on-surface">
          {message.body}
        </p>

        {message.citation_url || footer ? (
          <div className="flex flex-col gap-2 border-t border-outline-variant/60 pt-2">
            {message.citation_url ? (
              <a
                href={message.citation_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex w-fit items-center gap-1.5 text-[13px] font-semibold text-primary hover:underline"
              >
                <span>{message.citation_label?.trim() || message.citation_url}</span>
                <span aria-hidden="true" className="text-xs">
                  ↗
                </span>
              </a>
            ) : null}
            {footer ? (
              <p className="text-[11px] font-medium text-on-surface-variant">
                {footer}
              </p>
            ) : null}
          </div>
        ) : null}
      </article>
    </div>
  );
}
