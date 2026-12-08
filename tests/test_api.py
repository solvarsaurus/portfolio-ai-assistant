import io
import json
from collections.abc import Callable

import httpx
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from filings.answer import NOT_FOUND, Citation, cache_key, prompt_version
from filings.api import Deps, create_app, log_json
from filings.cache import cache_put
from filings.llm import BudgetExhausted, Invalid, LLMResult, Ok, ScriptedLLM, Upstream429
from filings.llm import UpstreamError as LLMUpstreamError
from filings.retrieve import Filters, vector_literal

INDEX = "iv-test"
MODEL = "test-model"
RISK = "Our business faces many risks. Supply chain disruption could hurt revenue."


def axis(i: int) -> list[float]:
    v = [0.0] * 384
    v[i] = 1.0
    return v


def fake_embedder(texts: list[str]) -> list[list[float]]:
    return [axis(0) for _ in texts]


def down_embedder(texts: list[str]) -> list[list[float]]:
    raise httpx.ConnectError("embedder down")


@pytest.fixture
def index(db: ConnectionPool) -> ConnectionPool:
    rows = [
        ("AAPL", "Apple Inc.", 2024, "1A", RISK, axis(0)),
        ("AAPL", "Apple Inc.", 2023, "7", "Revenue grew in services.", axis(1)),
        ("MSFT", "Microsoft Corp.", 2024, "7", "Cloud revenue grew.", axis(2)),
    ]
    with db.connection() as conn:
        for ticker, company, year, item, text, v in rows:
            conn.execute(
                "INSERT INTO chunks (ticker, company, fiscal_year, item, url, char_start,"
                " char_end, text, embedding) VALUES (%s, %s, %s, %s, %s, 0, %s, %s, %s::vector)",
                (ticker, company, year, item, f"https://sec.example/{ticker}/{year}", len(text),
                 text, vector_literal(v)),
            )  # fmt: skip
        conn.execute("INSERT INTO index_meta (key, value) VALUES ('index_version', %s)", (INDEX,))
    return db


def client_for(
    pool: ConnectionPool,
    responses: list[LLMResult],
    embedder=fake_embedder,
    peer: str = "testclient",
    trusted: frozenset[str] = frozenset({"127.0.0.1"}),
    log: Callable[[dict], None] = lambda record: None,
) -> tuple[TestClient, ScriptedLLM]:
    llm = ScriptedLLM(list(responses))
    deps = Deps(
        pool=pool,
        embedder=embedder,
        llm=llm,
        model_id=MODEL,
        trusted_proxies=trusted,
        now=lambda: 1000.0,
        log=log,
    )
    return TestClient(create_app(deps), client=(peer, 50000)), llm


def answered(text: str = "Supply chain disruption is a risk [1].", ids=(1,)) -> Ok:
    return Ok(data={"answer": text, "cited_ids": list(ids)}, tokens=4000)


def stored_answers(pool: ConnectionPool) -> int:
    with pool.connection() as conn:
        row = conn.execute("SELECT count(*) FROM answers").fetchone()
    assert row is not None
    return row[0]


@pytest.mark.parametrize(
    "body",
    [
        {"question": "hi"},
        {"question": "x" * 501},
        {"question": "What are the risks?", "tickers": ["A", "B", "C", "D", "E", "F"]},
        {"question": "What are the risks?", "years": [2019]},
        {"question": "What are the risks?", "years": [2023, 2024, 2025, 2023]},
        {"question": "What are the risks?", "extra": 1},
    ],
)
def test_bad_body_422_no_llm_call(index: ConnectionPool, body: dict) -> None:
    client, llm = client_for(index, [])
    response = client.post("/v1/ask", json=body)
    assert response.status_code == 422
    assert llm.calls == []


def test_malformed_json_422(index: ConnectionPool) -> None:
    client, llm = client_for(index, [])
    response = client.post("/v1/ask", content=b"{not json")
    assert response.status_code == 422
    assert llm.calls == []


def test_unknown_ticker_422_no_llm_call(index: ConnectionPool) -> None:
    client, llm = client_for(index, [answered()])
    response = client.post("/v1/ask", json={"question": "What are the risks?", "tickers": ["XYZ"]})
    assert response.status_code == 422
    assert llm.calls == []
    ok = client.post("/v1/ask", json={"question": "What are the risks?", "tickers": ["aapl"]})
    assert ok.status_code == 200
    assert [c["ticker"] for c in ok.json()["citations"]] == ["AAPL"]


def test_body_over_4kb_413(index: ConnectionPool) -> None:
    client, llm = client_for(index, [])
    body = b'{"question": "' + b"x" * 4200 + b'"}'
    assert client.post("/v1/ask", content=body).status_code == 413
    assert llm.calls == []


def test_post_without_content_length_411(index: ConnectionPool) -> None:
    client, llm = client_for(index, [])
    response = client.post("/v1/ask", content=iter([b'{"question": "What are the risks?"}']))
    assert response.status_code == 411
    assert llm.calls == []


def test_rate_limit_429_retry_after(index: ConnectionPool) -> None:
    client, llm = client_for(index, [])
    codes = [client.post("/v1/ask", json={"question": "hi"}).status_code for _ in range(5)]
    assert codes == [422] * 5
    response = client.post("/v1/ask", json={"question": "hi"})
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0
    assert llm.calls == []


def test_xff_ignored_from_untrusted_peer(index: ConnectionPool) -> None:
    client, _ = client_for(index, [], peer="10.0.0.9")
    for i in range(5):
        headers = {"X-Forwarded-For": f"1.2.3.{i}"}
        client.post("/v1/ask", json={"question": "hi"}, headers=headers)
    response = client.post(
        "/v1/ask", json={"question": "hi"}, headers={"X-Forwarded-For": "9.9.9.9"}
    )
    assert response.status_code == 429  # all six were bucketed as 10.0.0.9


def test_security_headers(index: ConnectionPool) -> None:
    client, _ = client_for(index, [])
    responses = [
        client.get("/healthz"),
        client.get("/v1/companies"),
        client.get("/nope"),
        client.post("/v1/ask", json={"question": "hi"}),
        client.options(
            "/v1/ask",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
        ),
    ]
    for response in responses:
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Content-Security-Policy"] == "default-src 'none'"


def test_cors_only_github_io(index: ConnectionPool) -> None:
    client, _ = client_for(index, [])

    def preflight(origin: str):
        return client.options(
            "/v1/ask",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    assert "access-control-allow-origin" not in preflight("https://evil.example").headers
    good = preflight("https://solvarsaurus.github.io")
    assert good.headers["access-control-allow-origin"] == "https://solvarsaurus.github.io"


def test_cache_hit_no_llm_call(index: ConnectionPool) -> None:
    client, llm = client_for(index, [answered()])
    first = client.post("/v1/ask", json={"question": "What are the risks?"})
    second = client.post("/v1/ask", json={"question": "  what are the RISKS "})
    assert first.json()["cached"] is False
    assert second.json()["cached"] is True
    assert second.json()["answer"] == first.json()["answer"]
    assert second.json()["citations"] == first.json()["citations"]
    assert len(llm.calls) == 1


def test_budget_exhausted_returns_cache_only(index: ConnectionPool) -> None:
    with index.connection() as conn:
        key = cache_key("Old question", Filters(), INDEX, prompt_version(), MODEL)
        cache_put(conn, key, INDEX, "Old question", axis(0), "answered", {"status": "answered"})
    client, llm = client_for(index, [BudgetExhausted()])
    response = client.post("/v1/ask", json={"question": "What are the risks?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "cache_only"
    assert body["answer"] is None
    assert body["suggestions"] == ["Old question"]
    assert len(llm.calls) == 1
    assert stored_answers(index) == 1


def test_upstream_429_returns_cache_only(index: ConnectionPool) -> None:
    client, _ = client_for(index, [Upstream429(retry_after_s=7)])
    response = client.post("/v1/ask", json={"question": "What are the risks?"})
    assert response.status_code == 200
    assert response.json()["status"] == "cache_only"
    assert stored_answers(index) == 0


def test_upstream_error_502(index: ConnectionPool) -> None:
    client, _ = client_for(index, [LLMUpstreamError("http 503")])
    response = client.post("/v1/ask", json={"question": "What are the risks?"})
    assert response.status_code == 502
    assert response.json() == {"status": "upstream_error"}
    assert stored_answers(index) == 0


@pytest.mark.parametrize(
    "result",
    [Invalid("truncated"), Invalid("schema"), answered("No marker here.", ids=())],
)
def test_invalid_answer_not_cached(index: ConnectionPool, result: LLMResult) -> None:
    client, _ = client_for(index, [result])
    response = client.post("/v1/ask", json={"question": "What are the risks?"})
    assert response.status_code == 200
    assert response.json()["status"] == "no_cited_answer"
    assert response.json()["answer"] is None
    assert stored_answers(index) == 0


def test_not_found_is_cached(index: ConnectionPool) -> None:
    client, llm = client_for(index, [answered(NOT_FOUND, ids=())])
    first = client.post("/v1/ask", json={"question": "Who won the 1950 World Cup?"})
    assert first.json()["status"] == "not_found"
    assert first.json()["answer"] == NOT_FOUND
    second = client.post("/v1/ask", json={"question": "Who won the 1950 World Cup?"})
    assert second.json()["cached"] is True
    assert len(llm.calls) == 1


def test_embedder_down_returns_503_without_llm_call(index: ConnectionPool) -> None:
    client, llm = client_for(index, [answered()], embedder=down_embedder)
    response = client.post("/v1/ask", json={"question": "What are the risks?"})
    assert response.status_code == 503
    assert response.json() == {"status": "embedder_unavailable"}
    assert llm.calls == []


def test_answered_flow(index: ConnectionPool) -> None:
    client, llm = client_for(index, [answered()])
    response = client.post(
        "/v1/ask", json={"question": "What are the risks?", "tickers": ["AAPL"], "years": [2024]}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["cached"] is False
    assert body["answer"] == "Supply chain disruption is a risk [1]."
    assert body["latency_ms"] >= 0
    assert body["citations"] == [
        Citation(1, "AAPL", 2024, "1A", "https://sec.example/AAPL/2024", RISK).__dict__
    ]
    (call,) = llm.calls
    assert call["budget_key"] == "p1"
    assert call["max_out"] == 1000
    assert "What are the risks?" in call["messages"][1]["content"]


def test_companies_and_healthz(index: ConnectionPool) -> None:
    client, _ = client_for(index, [])
    assert client.get("/healthz").json() == {"ok": True, "index_version": INDEX}
    assert client.get("/v1/companies").json() == [
        {"ticker": "AAPL", "name": "Apple Inc.", "years": [2023, 2024]},
        {"ticker": "MSFT", "name": "Microsoft Corp.", "years": [2024]},
    ]


def test_no_hits_returns_not_found_without_llm_call(index: ConnectionPool) -> None:
    client, llm = client_for(index, [answered()])
    body = {"question": "What did the stock do?", "tickers": ["MSFT"], "years": [2025]}
    response = client.post("/v1/ask", json=body)
    assert response.status_code == 200
    assert response.json()["status"] == "not_found"
    assert response.json()["answer"] == NOT_FOUND
    assert llm.calls == []


def test_ask_logs_one_json_record_without_the_question(index: ConnectionPool) -> None:
    records: list[dict] = []
    client, _ = client_for(index, [answered()], log=records.append)
    response = client.post("/v1/ask", json={"question": "What are the risks?"})
    (record,) = records
    assert record["event"] == "ask"
    assert record["request_id"] == response.headers["X-Request-Id"]
    assert record["http_status"] == 200
    assert record["status"] == "answered"
    assert record["cached"] is False
    assert record["tokens"] == 4000
    assert set(record["stages_ms"]) == {"cache", "embed", "search", "llm"}
    assert all(isinstance(ms, int) and ms >= 0 for ms in record["stages_ms"].values())
    assert record["latency_ms"] >= 0
    assert "risks" not in json.dumps(record).lower()


def test_cache_hit_logs_no_tokens(index: ConnectionPool) -> None:
    records: list[dict] = []
    client, _ = client_for(index, [answered()], log=records.append)
    client.post("/v1/ask", json={"question": "What are the risks?"})
    client.post("/v1/ask", json={"question": "What are the risks?"})
    hit = records[1]
    assert hit["cached"] is True
    assert hit["tokens"] == 0
    assert set(hit["stages_ms"]) == {"cache"}
    assert hit["request_id"] != records[0]["request_id"]


def test_refusals_are_logged(index: ConnectionPool) -> None:
    records: list[dict] = []
    client, _ = client_for(index, [], log=records.append)
    for _ in range(6):
        client.post("/v1/ask", json={"question": "hi", "tickers": ["SECRETWORD"]})
    assert [r["http_status"] for r in records] == [422] * 5 + [429]
    assert all(r["tokens"] == 0 and r["stages_ms"] == {} for r in records)
    assert "secretword" not in json.dumps(records).lower()


def test_log_json_writes_one_line() -> None:
    out = io.StringIO()
    log_json({"event": "ask", "http_status": 200}, out)
    assert out.getvalue().endswith("\n")
    assert json.loads(out.getvalue()) == {"event": "ask", "http_status": 200}
