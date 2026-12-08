import assert from "node:assert/strict";
import { test } from "node:test";

import { ask } from "./api.mjs";

const BODY = { question: "What are the risks?", tickers: [], years: [] };
const reply = (status, body = {}, headers = {}) => async () =>
  new Response(JSON.stringify(body), { status, headers });

test("no api base means offline, no fetch", async () => {
  const calls = [];
  const out = await ask("", BODY, async (...a) => calls.push(a));
  assert.deepEqual(out, { kind: "offline" });
  assert.equal(calls.length, 0);
});

test("200 returns the body", async () => {
  const data = { status: "answered", answer: "x [1]", citations: [] };
  assert.deepEqual(await ask("https://api", BODY, reply(200, data)), { kind: "ok", data });
});

test("429 reads Retry-After, with a default", async () => {
  const limited = reply(429, {}, { "Retry-After": "7" });
  assert.deepEqual(await ask("https://api", BODY, limited), { kind: "rate_limited", retryAfter: 7 });
  assert.deepEqual(await ask("https://api", BODY, reply(429)), { kind: "rate_limited", retryAfter: 12 });
});

test("network failure and 503 are offline", async () => {
  const fail = async () => {
    throw new TypeError("fetch failed");
  };
  assert.deepEqual(await ask("https://api", BODY, fail), { kind: "offline" });
  assert.deepEqual(await ask("https://api", BODY, reply(503)), { kind: "offline" });
});

test("422 and 502 give a readable error", async () => {
  for (const status of [422, 502, 500]) {
    const out = await ask("https://api", BODY, reply(status));
    assert.equal(out.kind, "error");
    assert.ok(out.message.length > 10);
  }
});
