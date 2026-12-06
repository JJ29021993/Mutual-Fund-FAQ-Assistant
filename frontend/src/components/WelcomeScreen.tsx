interface WelcomeScreenProps {
  welcomeMessage: string;
  starterQuestions: string[];
  onSelectQuestion: (question: string) => void;
  disabled?: boolean;
}

export function WelcomeScreen({
  welcomeMessage,
  starterQuestions,
  onSelectQuestion,
  disabled = false,
}: WelcomeScreenProps) {
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center gap-8 px-4 py-10 sm:px-8">
      <div className="flex flex-col gap-3">
        <div className="flex flex-col gap-1">
          <h2 className="font-display text-[28px] font-medium leading-9 tracking-[-0.01em] text-on-surface">
            Mutual Fund FAQ Assistant
          </h2>
          <p className="text-xs font-medium text-primary-container">
            HDFC &amp; Quantum Direct Growth · facts only
          </p>
        </div>
        <p className="max-w-2xl text-sm leading-[22px] text-on-surface-variant">
          {welcomeMessage}
        </p>
      </div>

      <div className="flex flex-col gap-3">
        <p className="text-xs font-medium text-on-surface-variant">
          Try an example
        </p>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {starterQuestions.slice(0, 3).map((question) => (
            <button
              key={question}
              type="button"
              disabled={disabled}
              onClick={() => onSelectQuestion(question)}
              className="group flex flex-col justify-between gap-4 rounded-xl border border-outline-variant/70 bg-panel p-4 text-left transition hover:border-primary-container disabled:cursor-not-allowed disabled:opacity-60"
            >
              <span className="text-[13px] font-medium leading-snug text-on-surface group-hover:text-primary">
                {question}
              </span>
              <span
                aria-hidden="true"
                className="self-end text-outline transition group-hover:text-primary"
              >
                →
              </span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
