import type { Citation } from "../lib/api.mjs";

const safeUrl = (url: string) => (url.startsWith("https://") ? url : undefined);

export function Citations({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <section className="citations" aria-labelledby="citations-title">
      <h3 id="citations-title" className="citations__title">
        Sources
      </h3>
      <ol className="citations__list">
        {citations.map((c) => (
          <li key={c.n} id={`cite-${c.n}`} className="citation" tabIndex={-1}>
            <div className="citation__head">
              <span className="citation__n">[{c.n}]</span>
              <span className="citation__meta">
                {c.ticker} · fiscal {c.year} · Item {c.item}
              </span>
              {safeUrl(c.url) && (
                <a className="citation__link" href={safeUrl(c.url)} target="_blank" rel="noopener noreferrer">
                  Open filing<span className="visually-hidden"> (new tab)</span>
                </a>
              )}
            </div>
            <blockquote className="citation__quote">{c.quote}</blockquote>
          </li>
        ))}
      </ol>
    </section>
  );
}
