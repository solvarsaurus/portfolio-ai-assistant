import type { AskResponse } from "../lib/api.mjs";
import { splitMarkers } from "../lib/markers.mjs";
import { Citations } from "./Citations";

export type Shown = { question: string; response: AskResponse; source: "cached" | "live" };
export type Phase = "idle" | "retrieving" | "generating";

const STAGE = {
  retrieving: "Retrieving filing sections…",
  generating: "Generating a cited answer…",
} as const;

function AnswerText({ text }: { text: string }) {
  return (
    <p className="answer__text">
      {splitMarkers(text).map((part, i) =>
        part.type === "cite" ? (
          <a key={i} className="answer__cite" href={`#cite-${part.n}`} aria-label={`source ${part.n}`}>
            [{part.n}]
          </a>
        ) : (
          <span key={i}>{part.value}</span>
        ),
      )}
    </p>
  );
}

export function Answer({
  shown,
  phase,
  onSuggestion,
}: {
  shown: Shown | null;
  phase: Phase;
  onSuggestion: (question: string) => void;
}) {
  return (
    <section className="answer" aria-labelledby="answer-title" aria-busy={phase !== "idle"}>
      <div aria-live="polite">
        {phase !== "idle" && <p className="answer__stage">{STAGE[phase]}</p>}
      </div>
      {phase === "idle" && shown && <Body shown={shown} onSuggestion={onSuggestion} />}
    </section>
  );
}

function Body({ shown, onSuggestion }: { shown: Shown; onSuggestion: (q: string) => void }) {
  const r = shown.response;
  return (
    <>
      <div className="answer__head">
        <h2 id="answer-title" className="answer__question">
          {shown.question}
        </h2>
        <div className="answer__badges">
          {(shown.source === "cached" || r.cached) && <span className="badge">cached</span>}
          {shown.source === "live" && <span className="badge badge--live">live</span>}
          {shown.source === "live" && r.latency_ms !== undefined && (
            <span className="answer__latency">{r.latency_ms} ms</span>
          )}
        </div>
      </div>
      {r.status === "answered" && r.answer && <AnswerText text={r.answer} />}
      {r.status === "not_found" && (
        <>
          <p className="answer__text">{r.answer}</p>
          <p className="answer__hint">
            No indexed passage answers this. The assistant says so instead of guessing.
          </p>
        </>
      )}
      {r.status === "no_cited_answer" && (
        <p className="answer__text">
          The model&apos;s answer did not cite the filings correctly, so it is not shown. Try a narrower
          question or pick a company and year.
        </p>
      )}
      {r.status === "cache_only" && (
        <div className="answer__cache-only">
          <p className="answer__text">
            Live budget used today. The free model quota resets at 00:00 UTC. These questions have
            stored answers:
          </p>
          <ul className="suggestions">
            {(r.suggestions ?? []).map((q) => (
              <li key={q}>
                <button type="button" className="button button--quiet" onClick={() => onSuggestion(q)}>
                  {q}
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
      <Citations citations={r.citations} />
    </>
  );
}
