"use client";

interface Stage {
  key: string;
  label: string;
  state: "done" | "active" | "pending" | "failed";
}

/**
 * Instrument rail renders the backend pipeline and the latest request state.
 */
export default function StatusRail({ stages }: { stages: Stage[] }) {
  return (
    <aside
      aria-label="Pipeline status"
      className="sticky top-0 hidden h-screen w-[236px] shrink-0 border-r border-rule bg-paper-2/70 lg:flex lg:flex-col"
    >
      <div className="border-b border-rule px-5 py-4">
        <p className="fc-micro">pipeline</p>
        <p className="fc-micro-strong mt-1">face comparison → report</p>
      </div>

      <ol className="flex-1 px-5 py-4">
        {stages.length === 0 ? (
          <li className="fc-micro py-2">reading backend pipeline…</li>
        ) : null}
        {stages.map((stage, position) => (
          <li key={stage.key} className="relative flex gap-3 pb-4 last:pb-0">
            <span className="relative flex flex-col items-center">
              <span
                className={`mt-1 h-2.5 w-2.5 rounded-none border ${
                  stage.state === "pending"
                    ? "border-rule-2 bg-paper"
                    : stage.state === "active"
                      ? "border-accent bg-accent"
                      : stage.state === "failed"
                        ? "border-warn bg-warn"
                        : "border-ink bg-ink"
                }`}
              />
              {position < stages.length - 1 ? (
                <span
                  className={`mt-0.5 w-px flex-1 ${
                    stage.state === "done"
                      ? "bg-ink"
                      : stage.state === "failed"
                        ? "bg-warn"
                        : "bg-rule"
                  }`}
                />
              ) : null}
            </span>
            <span className="-mt-0.5">
              <span
                className={`fc-num block text-[12.5px] leading-tight ${
                  stage.state === "pending"
                    ? "text-ink-3"
                    : stage.state === "failed"
                      ? "text-warn"
                      : "text-ink"
                }`}
              >
                {stage.label}
              </span>
              <span className="fc-micro">
                {stage.state === "done"
                  ? "delivered"
                  : stage.state === "active"
                    ? "running"
                    : stage.state === "failed"
                      ? "failed"
                      : "queued"}
              </span>
            </span>
          </li>
        ))}
      </ol>

      <div className="border-t border-rule px-5 py-4">
        <p className="fc-micro">constraints</p>
        <ul className="mt-2 space-y-1">
          <li className="fc-num text-[11.5px] text-ink-2">no external ai apis</li>
          <li className="fc-num text-[11.5px] text-ink-2">no neural embeddings</li>
          <li className="fc-num text-[11.5px] text-ink-2">cpu only · local only</li>
        </ul>
      </div>
    </aside>
  );
}
