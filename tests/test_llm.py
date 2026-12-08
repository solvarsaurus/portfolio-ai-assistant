import json
from collections.abc import Callable
from datetime import date

import httpx
from psycopg_pool import ConnectionPool

from filings.llm import (
    BudgetExhausted,
    GroqLLM,
    Invalid,
    Ok,
    Upstream429,
    UpstreamError,
    estimate_tokens,
)

DAY = date(2026, 12, 8)
MESSAGES = [
    {"role": "system", "content": "Reply as JSON."},
    {"role": "user", "content": "<question>What is revenue?</question>"},
]
SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "cited_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "cited_ids"],
    "additionalProperties": False,
}
GOOD = {"answer": "Revenue grew [1].", "cited_ids": [1]}


def completion(content: object, total_tokens: int = 4100, finish_reason: str = "stop") -> dict:
    text = content if isinstance(content, str) else json.dumps(content)
    return {
        "choices": [{"message": {"content": text}, "finish_reason": finish_reason}],
        "usage": {"total_tokens": total_tokens},
    }


class Recorder:
    """Plays a list of replies (a Response or an exception) and records each request."""

    def __init__(self, replies: list[httpx.Response | Exception]) -> None:
        self.replies = replies
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_llm(
    pool: ConnectionPool,
    recorder: Recorder,
    today: Callable[[], date] = lambda: DAY,
    sleeps: list[float] | None = None,
) -> GroqLLM:
    client = httpx.Client(
        transport=httpx.MockTransport(recorder), base_url="https://groq.test/openai/v1"
    )
    sink = sleeps if sleeps is not None else []
    return GroqLLM(
        client,
        pool,
        model="openai/gpt-oss-120b",
        slices={"p1": 90000},
        today=today,
        sleep=sink.append,
    )


def used(pool: ConnectionPool, day: date = DAY) -> int:
    with pool.connection() as conn:
        row = conn.execute(
            "SELECT used FROM llm_budget WHERE budget_key = 'p1' AND day = %s", (day,)
        ).fetchone()
    return 0 if row is None else row[0]


def set_used(pool: ConnectionPool, value: int) -> None:
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO llm_budget (budget_key, day, used) VALUES ('p1', %s, %s)", (DAY, value)
        )


def test_request_carries_reasoning_low_and_cap(db: ConnectionPool) -> None:
    rec = Recorder([httpx.Response(200, json=completion(GOOD))])
    result = make_llm(db, rec).complete(MESSAGES, SCHEMA, budget_key="p1", max_out=1000)
    assert result == Ok(data=GOOD, tokens=4100)
    sent = json.loads(rec.requests[0].content)
    assert rec.requests[0].url.path == "/openai/v1/chat/completions"
    assert sent["model"] == "openai/gpt-oss-120b"
    assert sent["reasoning_effort"] == "low"
    assert sent["max_completion_tokens"] == 1000
    assert sent["temperature"] == 0
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["response_format"]["json_schema"]["schema"] == SCHEMA
    assert sent["messages"] == MESSAGES


def test_budget_exhausted_before_call(db: ConnectionPool) -> None:
    set_used(db, 89000)
    rec = Recorder([])
    result = make_llm(db, rec).complete(MESSAGES, SCHEMA, budget_key="p1", max_out=5000)
    assert result == BudgetExhausted()
    assert rec.requests == []
    assert used(db) == 89000


def test_budget_counts_real_usage(db: ConnectionPool) -> None:
    rec = Recorder([httpx.Response(200, json=completion(GOOD, total_tokens=4100))])
    make_llm(db, rec).complete(MESSAGES, SCHEMA, budget_key="p1", max_out=1000)
    assert used(db) == 4100


def test_budget_survives_new_instance(db: ConnectionPool) -> None:
    first = Recorder([httpx.Response(200, json=completion(GOOD, total_tokens=4100))])
    make_llm(db, first).complete(MESSAGES, SCHEMA, budget_key="p1", max_out=1000)
    second = Recorder([httpx.Response(200, json=completion(GOOD, total_tokens=900))])
    make_llm(db, second).complete(MESSAGES, SCHEMA, budget_key="p1", max_out=1000)
    assert used(db) == 5000


def test_new_utc_day_has_fresh_budget(db: ConnectionPool) -> None:
    set_used(db, 89000)
    tomorrow = date(2026, 12, 9)
    rec = Recorder([httpx.Response(200, json=completion(GOOD, total_tokens=4100))])
    result = make_llm(db, rec, today=lambda: tomorrow).complete(
        MESSAGES, SCHEMA, budget_key="p1", max_out=1000
    )
    assert isinstance(result, Ok)
    assert used(db, tomorrow) == 4100
    assert used(db, DAY) == 89000


def test_truncated_is_invalid_and_counted(db: ConnectionPool) -> None:
    rec = Recorder(
        [httpx.Response(200, json=completion('{"answer": "Rev', 1000, finish_reason="length"))]
    )
    result = make_llm(db, rec).complete(MESSAGES, SCHEMA, budget_key="p1", max_out=1000)
    assert result == Invalid("truncated")
    assert used(db) == 1000


def test_schema_mismatch_is_invalid(db: ConnectionPool) -> None:
    rec = Recorder(
        [
            httpx.Response(200, json=completion({"answer": 1}, 300)),
            httpx.Response(200, json=completion({"answer": "x", "cited_ids": ["1"]}, 300)),
            httpx.Response(200, json=completion("not json", 300)),
        ]
    )
    llm = make_llm(db, rec)
    for _ in range(3):
        assert llm.complete(MESSAGES, SCHEMA, budget_key="p1", max_out=1000) == Invalid("schema")
    assert used(db) == 900


def test_429_no_retry(db: ConnectionPool) -> None:
    rec = Recorder([httpx.Response(429, headers={"retry-after": "7"})])
    sleeps: list[float] = []
    result = make_llm(db, rec, sleeps=sleeps).complete(
        MESSAGES, SCHEMA, budget_key="p1", max_out=1000
    )
    assert result == Upstream429(retry_after_s=7)
    assert len(rec.requests) == 1
    assert sleeps == []


def test_5xx_retries_once_then_error_counts_estimate(db: ConnectionPool) -> None:
    rec = Recorder([httpx.Response(503), httpx.Response(502)])
    sleeps: list[float] = []
    result = make_llm(db, rec, sleeps=sleeps).complete(
        MESSAGES, SCHEMA, budget_key="p1", max_out=1000
    )
    assert isinstance(result, UpstreamError)
    assert len(rec.requests) == 2
    assert len(sleeps) == 1 and 0.5 <= sleeps[0] <= 1.5
    estimate = estimate_tokens(MESSAGES, 1000)
    assert estimate > 1000
    assert used(db) == estimate


def test_timeout_retries_once_then_counts_estimate(db: ConnectionPool) -> None:
    rec = Recorder([httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")])
    result = make_llm(db, rec).complete(MESSAGES, SCHEMA, budget_key="p1", max_out=1000)
    assert result == UpstreamError("timeout")
    assert len(rec.requests) == 2
    assert used(db) == estimate_tokens(MESSAGES, 1000)


def test_5xx_then_success_counts_only_real_usage(db: ConnectionPool) -> None:
    rec = Recorder([httpx.Response(500), httpx.Response(200, json=completion(GOOD, 4100))])
    result = make_llm(db, rec).complete(MESSAGES, SCHEMA, budget_key="p1", max_out=1000)
    assert result == Ok(data=GOOD, tokens=4100)
    assert used(db) == 4100
