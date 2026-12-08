import type { FormEvent } from "react";

export type Company = { ticker: string; name: string; years: number[] };
const YEARS = [2025, 2024, 2023];

export function AskForm({
  question,
  ticker,
  year,
  companies,
  busy,
  blocked,
  onChange,
  onAsk,
}: {
  question: string;
  ticker: string;
  year: string;
  companies: Company[];
  busy: boolean;
  blocked: boolean;
  onChange: (field: "question" | "ticker" | "year", value: string) => void;
  onAsk: () => void;
}) {
  const submit = (e: FormEvent) => {
    e.preventDefault();
    onAsk();
  };
  return (
    <form className="ask" onSubmit={submit} aria-labelledby="ask-title">
      <h2 id="ask-title" className="ask__title">
        Ask your own question
      </h2>
      <label className="field">
        <span className="field__label">Question</span>
        <textarea
          className="field__control field__control--area"
          value={question}
          minLength={3}
          maxLength={500}
          required
          rows={3}
          placeholder="e.g. How did revenue change from 2023 to 2024?"
          onChange={(e) => onChange("question", e.target.value)}
        />
      </label>
      <div className="ask__filters">
        <label className="field">
          <span className="field__label">Company</span>
          <select className="field__control" value={ticker} onChange={(e) => onChange("ticker", e.target.value)}>
            <option value="">All companies</option>
            {companies.map((c) => (
              <option key={c.ticker} value={c.ticker}>
                {c.ticker} · {c.name}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          <span className="field__label">Fiscal year</span>
          <select className="field__control" value={year} onChange={(e) => onChange("year", e.target.value)}>
            <option value="">All years</option>
            {YEARS.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
        </label>
      </div>
      <button type="submit" className="button button--primary" disabled={busy || blocked}>
        {busy ? "Asking…" : "Ask"}
      </button>
    </form>
  );
}
