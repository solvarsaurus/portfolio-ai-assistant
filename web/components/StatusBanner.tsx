export type Online = "checking" | "online" | "offline";

export function StatusBanner({
  online,
  retryLeft,
  error,
  onRecheck,
}: {
  online: Online;
  retryLeft: number;
  error: string | null;
  onRecheck: () => void;
}) {
  return (
    <div className="banners" role="status" aria-live="polite">
      {online === "offline" && (
        <div className="banner banner--warn">
          <p>
            <strong>Live backend offline.</strong> The demo runs on a home server. The answers below
            come from the static cache.
          </p>
          <button type="button" className="button button--quiet" onClick={onRecheck}>
            Check again
          </button>
        </div>
      )}
      {retryLeft > 0 && (
        <div className="banner banner--warn">
          <p>
            <strong>Rate limit reached.</strong> You can ask again in {retryLeft} s.
          </p>
        </div>
      )}
      {error && (
        <div className="banner banner--error">
          <p>
            <strong>Error.</strong> {error}
          </p>
        </div>
      )}
    </div>
  );
}
