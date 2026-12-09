import pytest
from psycopg_pool import ConnectionPool

from filings.answer import cache_key, prompt_version
from filings.cache import cache_put
from filings.retrieve import Filters
from scripts.export_cached_answers import export

INDEX = "iv-test"
MODEL = "test-model"
VEC = [1.0] + [0.0] * 383


def put(
    pool: ConnectionPool,
    question: str,
    tickers: tuple[str, ...],
    years: tuple[int, ...],
    body: dict,
) -> None:
    key = cache_key(question, Filters(tickers, years), INDEX, prompt_version(), MODEL)
    with pool.connection() as conn:
        cache_put(conn, key, INDEX, question, VEC, body["status"], body)


@pytest.fixture
def cached(db: ConnectionPool) -> ConnectionPool:
    with db.connection() as conn:
        conn.execute("INSERT INTO index_meta (key, value) VALUES ('index_version', %s)", (INDEX,))
    citation = {
        "n": 1,
        "ticker": "ACME",
        "year": 2024,
        "item": "1",
        "url": "https://e.x/a",
        "quote": "1,450 employees",
    }
    put(
        db,
        "How many employees?",
        ("ACME",),
        (2024,),
        {"status": "answered", "answer": "1,450 [1].", "citations": [citation]},
    )
    put(
        db,
        "Who is the CEO of BOLT?",
        (),
        (),
        {"status": "not_found", "answer": "Not found in the indexed filings.", "citations": []},
    )
    return db


def test_exports_samples_in_order(cached: ConnectionPool) -> None:
    samples = [
        {"question": "Who is the CEO of BOLT?", "tickers": [], "years": []},
        {"question": "how many employees", "tickers": ["acme"], "years": [2024]},
    ]
    with cached.connection() as conn:
        out = export(conn, samples, MODEL)
    assert out["index_version"] == INDEX
    assert [a["question"] for a in out["answers"]] == [s["question"] for s in samples]
    assert out["answers"][0]["status"] == "not_found"
    first = out["answers"][1]
    assert first["status"] == "answered"
    assert first["citations"][0]["quote"] == "1,450 employees"
    assert first["tickers"] == ["acme"] and first["years"] == [2024]


def test_sample_missing_from_cache_fails(cached: ConnectionPool) -> None:
    samples = [{"question": "How many employees?", "tickers": [], "years": []}]  # other filters
    with cached.connection() as conn, pytest.raises(SystemExit, match="How many employees"):
        export(conn, samples, MODEL)


def test_other_model_misses_cache(cached: ConnectionPool) -> None:
    samples = [{"question": "Who is the CEO of BOLT?", "tickers": [], "years": []}]
    with cached.connection() as conn, pytest.raises(SystemExit, match="not in the answer cache"):
        export(conn, samples, "other-model")


def test_no_index_fails(db: ConnectionPool) -> None:
    with db.connection() as conn, pytest.raises(SystemExit, match="no index"):
        export(conn, [], MODEL)
