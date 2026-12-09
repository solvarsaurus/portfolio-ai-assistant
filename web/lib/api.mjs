/**
 * @typedef {{n: number, ticker: string, year: number, item: string, url: string, quote: string}} Citation
 * @typedef {"answered" | "not_found" | "cache_only" | "no_cited_answer"} Status
 * @typedef {{status: Status, answer: string | null, citations: Citation[], cached?: boolean,
 *   latency_ms?: number, suggestions?: string[]}} AskResponse
 * @typedef {{question: string, tickers: string[], years: number[]}} AskBody
 * @typedef {{kind: "ok", data: AskResponse} | {kind: "rate_limited", retryAfter: number}
 *   | {kind: "offline"} | {kind: "error", message: string}} Outcome
 */

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";
const ASK_TIMEOUT_MS = 45000; // Groq call + one retry
const HEALTH_TIMEOUT_MS = 5000;

/**
 * @param {string} base
 * @param {AskBody} body
 * @param {typeof fetch} fetchImpl
 * @returns {Promise<Outcome>}
 */
export async function ask(base, body, fetchImpl = fetch) {
  if (!base) return { kind: "offline" };
  let res;
  try {
    res = await fetchImpl(`${base}/v1/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(ASK_TIMEOUT_MS),
    });
  } catch {
    return { kind: "offline" };
  }
  if (res.ok) return { kind: "ok", data: await res.json() };
  if (res.status === 429) {
    return { kind: "rate_limited", retryAfter: Number(res.headers.get("Retry-After")) || 12 };
  }
  if (res.status === 503) return { kind: "offline" }; // embedder or index down
  if (res.status === 422) {
    return {
      kind: "error",
      message: "The question needs 3 to 500 characters, and the filters must name indexed companies and years.",
    };
  }
  if (res.status === 502) {
    return { kind: "error", message: "The language model did not answer. Try again in a minute." };
  }
  return { kind: "error", message: `The server sent an unexpected reply (HTTP ${res.status}).` };
}

/**
 * @param {string} base
 * @param {typeof fetch} fetchImpl
 * @returns {Promise<boolean>}
 */
export async function isOnline(base, fetchImpl = fetch) {
  if (!base) return false;
  try {
    const res = await fetchImpl(`${base}/healthz`, { signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS) });
    return res.ok && (await res.json()).ok === true;
  } catch {
    return false;
  }
}

/**
 * @param {string} base
 * @param {typeof fetch} fetchImpl
 * @returns {Promise<Array<{ticker: string, name: string, years: number[]}>>}
 */
export async function companies(base, fetchImpl = fetch) {
  if (!base) return [];
  try {
    const res = await fetchImpl(`${base}/v1/companies`, { signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS) });
    return res.ok ? await res.json() : [];
  } catch {
    return [];
  }
}
