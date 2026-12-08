"""Groq chat wrapper with a durable daily token budget.

Self-contained on purpose: it imports only the stdlib and third-party packages, so other
projects can copy it with its tests. Budget table (Postgres):

    llm_budget(budget_key text, day date, used int, PRIMARY KEY (budget_key, day))
"""

import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal, Protocol

import httpx
import tiktoken
from psycopg_pool import ConnectionPool

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
TIMEOUT = httpx.Timeout(30.0, connect=5.0)
DEFAULT_RETRY_AFTER_S = 60

_ENC = tiktoken.get_encoding("o200k_base")


@dataclass(frozen=True)
class Ok:
    data: dict
    tokens: int


@dataclass(frozen=True)
class BudgetExhausted:
    pass


@dataclass(frozen=True)
class Upstream429:
    retry_after_s: int


@dataclass(frozen=True)
class UpstreamError:
    reason: str


@dataclass(frozen=True)
class Invalid:
    reason: Literal["truncated", "schema"]


LLMResult = Ok | BudgetExhausted | Upstream429 | UpstreamError | Invalid


class LLM(Protocol):
    def complete(
        self, messages: list[dict], schema: dict, budget_key: str, max_out: int
    ) -> LLMResult: ...


def estimate_tokens(messages: list[dict], max_out: int) -> int:
    """Reserve input + the output cap: the worst case Groq can charge for one call."""
    return len(_ENC.encode(json.dumps(messages))) + max_out


def groq_client(api_key: str) -> httpx.Client:
    """One shared client with a fixed host."""
    return httpx.Client(
        base_url=GROQ_BASE_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=TIMEOUT,
    )


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _matches(value: Any, schema: dict) -> bool:
    """Small JSON Schema subset: type, properties, required, items. No jsonschema dependency."""
    kind = schema.get("type")
    if kind is not None:
        if isinstance(value, bool) and kind in ("integer", "number"):
            return False
        if not isinstance(value, _JSON_TYPES[kind]):
            return False
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", [])):
            return False
        return all(_matches(value[k], s) for k, s in props.items() if k in value)
    if isinstance(value, list) and "items" in schema:
        return all(_matches(v, schema["items"]) for v in value)
    return True


def _retry_after(response: httpx.Response) -> int:
    try:
        return max(0, round(float(response.headers["retry-after"])))
    except (KeyError, ValueError):
        return DEFAULT_RETRY_AFTER_S


class GroqLLM:
    def __init__(
        self,
        client: httpx.Client,
        pool: ConnectionPool,
        model: str,
        slices: dict[str, int],
        today: Callable[[], date] = lambda: datetime.now(UTC).date(),
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.pool = pool
        self.model = model
        self.slices = slices
        self.today = today
        self.sleep = sleep

    def _used(self, key: str, day: date) -> int:
        with self.pool.connection() as conn:
            row = conn.execute(
                "SELECT used FROM llm_budget WHERE budget_key = %s AND day = %s", (key, day)
            ).fetchone()
        return 0 if row is None else row[0]

    def _add(self, key: str, day: date, tokens: int) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                "INSERT INTO llm_budget (budget_key, day, used) VALUES (%s, %s, %s) "
                "ON CONFLICT (budget_key, day) "
                "DO UPDATE SET used = llm_budget.used + EXCLUDED.used",
                (key, day, tokens),
            )

    def complete(
        self, messages: list[dict], schema: dict, budget_key: str, max_out: int
    ) -> LLMResult:
        day = self.today()
        estimate = estimate_tokens(messages, max_out)
        # ponytail: plain read, no reservation. One process per budget key, so a concurrent
        # overshoot is at most one call. Add a row lock if a key ever gets two writers.
        if self._used(budget_key, day) + estimate > self.slices[budget_key]:
            return BudgetExhausted()

        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "reasoning_effort": "low",
            "max_completion_tokens": max_out,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reply", "strict": True, "schema": schema},
            },
        }
        failure = "timeout"
        for attempt in range(2):
            if attempt:
                self.sleep(random.uniform(0.5, 1.5))
            try:
                response = self.client.post("/chat/completions", json=body, timeout=TIMEOUT)
            except httpx.TimeoutException:
                failure = "timeout"
                continue
            except httpx.TransportError as exc:
                failure = f"transport: {type(exc).__name__}"
                continue
            if response.status_code == 429:
                return Upstream429(retry_after_s=_retry_after(response))
            if response.status_code >= 500:
                failure = f"http {response.status_code}"
                continue
            if response.status_code != 200:
                return UpstreamError(f"http {response.status_code}")
            return self._parse(response, schema, budget_key, day, estimate)

        # The call may have run upstream: count the reserved estimate.
        self._add(budget_key, day, estimate)
        return UpstreamError(failure)

    def _parse(
        self, response: httpx.Response, schema: dict, key: str, day: date, estimate: int
    ) -> LLMResult:
        try:
            payload = response.json()
            tokens = int(payload["usage"]["total_tokens"])
            choice = payload["choices"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            self._add(key, day, estimate)
            return UpstreamError("malformed response")
        self._add(key, day, tokens)
        if choice.get("finish_reason") == "length":
            return Invalid("truncated")
        try:
            data = json.loads(choice["message"]["content"])
        except (ValueError, KeyError, TypeError):
            return Invalid("schema")
        if not isinstance(data, dict) or not _matches(data, schema):
            return Invalid("schema")
        return Ok(data=data, tokens=tokens)


@dataclass
class ScriptedLLM:
    """The second adapter: plays fixed results and records every call. For tests and evals."""

    responses: list[LLMResult]
    calls: list[dict] = field(default_factory=list)

    def complete(
        self, messages: list[dict], schema: dict, budget_key: str, max_out: int
    ) -> LLMResult:
        self.calls.append(
            {"messages": messages, "schema": schema, "budget_key": budget_key, "max_out": max_out}
        )
        return self.responses.pop(0)
