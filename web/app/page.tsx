"use client";

import { useCallback, useEffect, useState } from "react";

import { Answer, type Phase, type Shown } from "../components/Answer";
import { AskForm, type Company } from "../components/AskForm";
import { StatusBanner, type Online } from "../components/StatusBanner";
import { API_BASE, type AskResponse, ask, companies as fetchCompanies, isOnline } from "../lib/api.mjs";
import cachedFile from "../public/cached-answers.json";

type CachedEntry = AskResponse & { question: string; tickers: string[]; years: number[] };
const cached = cachedFile as { fixture?: boolean; answers: CachedEntry[] };
const REPO = "https://github.com/solvarsaurus/portfolio-ai-assistant";
const GENERATING_AFTER_MS = 1500; // the API is one call; the stage text is a client-side estimate

const fromCache = (e: CachedEntry): Shown => ({ question: e.question, response: e, source: "cached" });

export default function Page() {
  const [online, setOnline] = useState<Online>("checking");
  const [companyList, setCompanyList] = useState<Company[]>([]);
  const [shown, setShown] = useState<Shown | null>(cached.answers[0] ? fromCache(cached.answers[0]) : null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [retryLeft, setRetryLeft] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [form, setForm] = useState({ question: "", ticker: "", year: "" });

  const applyHealth = useCallback(async (up: boolean) => {
    setOnline(up ? "online" : "offline");
    if (up) setCompanyList(await fetchCompanies(API_BASE));
  }, []);

  useEffect(() => {
    isOnline(API_BASE).then(applyHealth);
  }, [applyHealth]);

  const recheck = () => {
    setOnline("checking");
    isOnline(API_BASE).then(applyHealth);
  };

  useEffect(() => {
    if (retryLeft <= 0) return;
    const t = setTimeout(() => setRetryLeft((s) => s - 1), 1000);
    return () => clearTimeout(t);
  }, [retryLeft]);

  const run = async (question: string, tickers: string[], years: number[]) => {
    setError(null);
    setPhase("retrieving");
    const stage = setTimeout(() => setPhase("generating"), GENERATING_AFTER_MS);
    const out = await ask(API_BASE, { question, tickers, years });
    clearTimeout(stage);
    setPhase("idle");
    if (out.kind === "ok") {
      setOnline("online");
      setShown({ question, response: out.data, source: "live" });
    } else if (out.kind === "rate_limited") {
      setRetryLeft(out.retryAfter);
    } else if (out.kind === "offline") {
      setOnline("offline");
      setError("The live backend did not answer. Pick an example question to see a stored answer.");
    } else {
      setError(out.message);
    }
  };

  const onAsk = () =>
    run(form.question.trim(), form.ticker ? [form.ticker] : [], form.year ? [Number(form.year)] : []);

  const onSuggestion = (q: string) => {
    setForm({ question: q, ticker: "", year: "" });
    void run(q, [], []);
  };

  return (
    <div className="page">
      <header className="masthead">
        <p className="masthead__eyebrow">Portfolio project · retrieval-augmented generation + evals</p>
        <h1 className="masthead__title">AI Assistant</h1>
        <p className="masthead__lede">
          Ask about US companies&apos; 10-K annual reports. Every answer cites the filing section it
          comes from, and code checks each citation before the answer is shown.
        </p>
        <p className="masthead__links">
          <a href={REPO}>Source code and eval results on GitHub</a>
        </p>
      </header>

      <StatusBanner online={online} retryLeft={retryLeft} error={error} onRecheck={recheck} />

      <main className="layout">
        <div className="layout__answer">
          <Answer shown={shown} phase={phase} onSuggestion={onSuggestion} />
        </div>

        <div className="layout__side">
          <AskForm
            {...form}
            companies={companyList}
            busy={phase !== "idle"}
            blocked={retryLeft > 0}
            onChange={(field, value) => setForm((f) => ({ ...f, [field]: value }))}
            onAsk={onAsk}
          />

          <section className="examples" aria-labelledby="examples-title">
            <h2 id="examples-title" className="examples__title">
              Example questions <span className="badge">cached</span>
            </h2>
            {cached.fixture && (
              <p className="examples__note">
                Demo data: made-up companies (ACME, BOLT, CRUX) until the real index is built.
              </p>
            )}
            <ul className="examples__list">
              {cached.answers.map((e) => (
                <li key={e.question}>
                  <button
                    type="button"
                    className="example"
                    aria-pressed={shown?.source === "cached" && shown.question === e.question}
                    onClick={() => {
                      setError(null);
                      setShown(fromCache(e));
                    }}
                  >
                    {e.question}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        </div>
      </main>

      <footer className="footer">
        <p>
          Answers come from a language model over public SEC filings. They can be wrong; check the cited
          source. Not investment advice.
        </p>
      </footer>
    </div>
  );
}
