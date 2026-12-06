interface DisclaimerBannerProps {
  disclaimer: string;
}

/** High-contrast always-visible header bar from the Stitch compliance shell. */
export function DisclaimerBanner({ disclaimer }: DisclaimerBannerProps) {
  return (
    <header
      className="sticky top-0 z-50 flex w-full shrink-0 items-center justify-between gap-3 bg-primary px-4 py-2.5 text-on-primary sm:px-6"
      role="banner"
    >
      <div className="flex items-center gap-2.5">
        <span
          className="inline-flex h-4 w-4 items-center justify-center rounded-full border border-on-primary-container/70 text-[0.65rem] font-bold text-on-primary-container"
          aria-hidden="true"
        >
          ✓
        </span>
        <p className="text-[13px] font-semibold tracking-tight sm:text-sm">
          {disclaimer}
        </p>
      </div>
      <p className="hidden text-xs text-on-primary-container sm:block">
        Official AMC, AMFI &amp; SEBI sources only
      </p>
    </header>
  );
}
