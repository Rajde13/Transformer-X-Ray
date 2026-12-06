import type { ReactNode } from "react";
import { ServerAsleep } from "../lib/data";

/** Loading: a skeleton in the shape of what is coming. */
export function MatrixSkeleton({ cells = 8, label = "Loading attention" }: { cells?: number; label?: string }) {
  return (
    <div className="skeleton" role="status" aria-label={label}>
      <div className="skeleton__grid" style={{ gridTemplateColumns: `repeat(${cells}, 1fr)` }}>
        {Array.from({ length: cells * cells }, (_, i) => (
          <span key={i} />
        ))}
      </div>
    </div>
  );
}

export function ErrorState({ error, onRetry, children }: { error: Error; onRetry: () => void; children?: ReactNode }) {
  const asleep = error instanceof ServerAsleep;
  return (
    <div className="state state--error" role="alert">
      <h3>{asleep ? "The model server is waking up." : "That trace did not load."}</h3>
      <p>
        {asleep
          ? "A free server sleeps when nobody uses it. It takes about a minute to start. The example sentences work right away."
          : error.message}
      </p>
      <div className="state__actions">
        <button type="button" className="btn btn--secondary" onClick={onRetry}>
          Try again
        </button>
        {children}
      </div>
    </div>
  );
}

export function EmptyState({ children }: { children: ReactNode }) {
  return (
    <div className="state">
      <h3>Pick a sentence to look inside.</h3>
      <p>Type German in the bar above, or start from one of these.</p>
      <p className="state__hint">
        The model learned from 29,000 photo captions, so it translates descriptions of scenes well: who is doing what,
        and where. Everyday conversation, like introducing yourself, mostly comes out wrong.
      </p>
      {children}
    </div>
  );
}
