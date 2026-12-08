"""HTTP API: POST /v1/ask, GET /v1/companies, GET /healthz."""

import json
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Annotated, Literal, TextIO

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from psycopg import Connection
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from filings.answer import (
    ANSWER_SCHEMA,
    NOT_FOUND,
    Citation,
    build_citations,
    build_messages,
    cache_key,
    check_answer,
    prompt_version,
)
from filings.cache import cache_get, cache_put, nearest_questions
from filings.embed import Embedder, embed_query
from filings.guard import TokenBucket, guard
from filings.llm import LLM, BudgetExhausted, Invalid, Ok, Upstream429, UpstreamError
from filings.retrieve import Filters, fill_context, retrieve

ALLOWED_ORIGIN = "https://solvarsaurus.github.io"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'",
}
BUDGET_KEY = "p1"
MAX_OUT = 1000


def log_json(record: dict, out: TextIO = sys.stdout) -> None:
    """One JSON line per ask. Never the question, the filters or the client IP."""
    out.write(json.dumps(record) + "\n")
    out.flush()


@contextmanager
def _timed(record: dict, stage: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        record["stages_ms"][stage] = round((time.perf_counter() - started) * 1000)


@dataclass(frozen=True)
class Deps:
    pool: ConnectionPool
    embedder: Embedder
    llm: LLM
    model_id: str
    trusted_proxies: frozenset[str]
    now: Callable[[], float] = time.monotonic
    log: Callable[[dict], None] = log_json


Year = Annotated[int, Field(ge=2023, le=2025)]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=500)
    tickers: list[str] = Field(default_factory=list, max_length=5)
    years: list[Year] = Field(default_factory=list, max_length=3)

    @field_validator("tickers")
    @classmethod
    def upper(cls, tickers: list[str]) -> list[str]:
        return [t.strip().upper() for t in tickers]


class AskResponse(BaseModel):
    status: Literal["answered", "not_found", "cache_only", "no_cited_answer"]
    answer: str | None = None
    citations: list[Citation] = []
    cached: bool = False
    latency_ms: int = 0
    suggestions: list[str] = []


def _index_version(conn: Connection) -> str | None:
    row = conn.execute("SELECT value FROM index_meta WHERE key = 'index_version'").fetchone()
    return None if row is None else row[0]


def _unknown_tickers(conn: Connection, tickers: list[str]) -> list[str]:
    rows = conn.execute(
        "SELECT t FROM unnest(%s::text[]) t"
        " WHERE NOT EXISTS (SELECT 1 FROM chunks WHERE ticker = t) ORDER BY t",
        (tickers,),
    ).fetchall()
    return [r[0] for r in rows]


def create_app(deps: Deps) -> FastAPI:
    app = FastAPI(title="AI Assistant", docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[ALLOWED_ORIGIN],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")  # added last = outermost, so CORS preflights get the headers too
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    bucket = TokenBucket(capacity=5, refill_per_s=1 / 12, now=deps.now)
    version = prompt_version()

    def reply(body: dict, started: float, cached: bool = False) -> JSONResponse:
        latency_ms = round((time.perf_counter() - started) * 1000)
        out = AskResponse(**body, cached=cached, latency_ms=latency_ms)
        return JSONResponse(out.model_dump(mode="json"))

    def answer(req: AskRequest, started: float, record: dict) -> JSONResponse:
        filters = Filters(tuple(req.tickers), tuple(req.years))
        with _timed(record, "cache"), deps.pool.connection() as conn:
            index_version = _index_version(conn)
            if index_version is None:
                return JSONResponse({"status": "index_unavailable"}, status_code=503)
            unknown = _unknown_tickers(conn, req.tickers)
            if unknown:
                return JSONResponse({"detail": f"unknown tickers: {unknown}"}, status_code=422)
            key = cache_key(req.question, filters, index_version, version, deps.model_id)
            cached = cache_get(conn, key)
        if cached is not None:
            record["cached"] = True
            return reply(cached, started, cached=True)

        try:
            with _timed(record, "embed"):
                q_vec = embed_query(deps.embedder, req.question)
        except Exception:
            return JSONResponse({"status": "embedder_unavailable"}, status_code=503)
        with _timed(record, "search"), deps.pool.connection() as conn:
            hits = fill_context(retrieve(conn, req.question, q_vec, filters, mode="hybrid"))

        # No DB connection is held during the LLM call.
        if hits:
            messages = build_messages(req.question, hits)
            with _timed(record, "llm"):
                result = deps.llm.complete(messages, ANSWER_SCHEMA, BUDGET_KEY, MAX_OUT)
        else:  # nothing to cite: do not spend budget
            result = Ok(data={"answer": NOT_FOUND, "cited_ids": []}, tokens=0)
        if isinstance(result, Ok):
            record["tokens"] = result.tokens
        match result:
            case BudgetExhausted() | Upstream429():
                with deps.pool.connection() as conn:
                    suggestions = nearest_questions(conn, q_vec, index_version)
                return reply({"status": "cache_only", "suggestions": suggestions}, started)
            case UpstreamError():
                return JSONResponse({"status": "upstream_error"}, status_code=502)
            case Invalid():
                return reply({"status": "no_cited_answer"}, started)
            case Ok(data=data):
                verdict = check_answer(data, len(hits))
                if verdict == "no_cited_answer":
                    return reply({"status": verdict}, started)
                citations = build_citations(data, hits) if verdict == "answered" else []
                body = {
                    "status": verdict,
                    "answer": data["answer"].strip(),
                    "citations": [asdict(c) for c in citations],
                }
                with deps.pool.connection() as conn:
                    cache_put(conn, key, index_version, req.question, q_vec, verdict, body)
                return reply(body, started)

    async def handle(request: Request, started: float, record: dict) -> JSONResponse:
        refusal = guard(request, bucket, deps.trusted_proxies)  # before the body is read
        if refusal is not None:
            return refusal
        try:
            req = AskRequest.model_validate_json(await request.body())
        except ValidationError as exc:
            return JSONResponse({"detail": json.loads(exc.json(include_url=False))}, 422)
        return await run_in_threadpool(answer, req, started, record)

    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(request: Request) -> JSONResponse:
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:16]
        record: dict = {"event": "ask", "request_id": request_id, "cached": False, "tokens": 0}
        record["stages_ms"] = {}  # filled by _timed: cache, embed, search, llm
        response = await handle(request, started, record)
        response.headers["X-Request-Id"] = request_id
        record["http_status"] = response.status_code
        record["status"] = json.loads(bytes(response.body)).get("status")
        record["latency_ms"] = round((time.perf_counter() - started) * 1000)
        deps.log(record)
        return response

    @app.get("/v1/companies")
    def companies() -> list[dict]:
        with deps.pool.connection() as conn:
            rows = conn.execute(
                "SELECT ticker, min(company), array_agg(DISTINCT fiscal_year ORDER BY fiscal_year)"
                " FROM chunks GROUP BY ticker ORDER BY ticker"
            ).fetchall()
        return [{"ticker": t, "name": name, "years": years} for t, name, years in rows]

    @app.get("/healthz")
    def healthz() -> dict:
        with deps.pool.connection() as conn:
            index_version = _index_version(conn)
        return {"ok": index_version is not None, "index_version": index_version}

    return app
