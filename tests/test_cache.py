import pytest
from psycopg_pool import ConnectionPool

from filings.cache import cache_get, cache_put, nearest_questions


def axis(i: int) -> list[float]:
    v = [0.0] * 384
    v[i] = 1.0
    return v


def test_cache_put_then_get(db: ConnectionPool) -> None:
    body = {"status": "answered", "answer": "Revenue grew [1].", "citations": []}
    with db.connection() as conn:
        assert cache_get(conn, "k1") is None
        cache_put(conn, "k1", "iv1", "revenue?", axis(0), "answered", body)
        assert cache_get(conn, "k1") == body


def test_cache_put_refuses_other_status(db: ConnectionPool) -> None:
    with db.connection() as conn:
        with pytest.raises(ValueError, match="not cacheable"):
            cache_put(conn, "k1", "iv1", "q", axis(0), "no_cited_answer", {})
        assert cache_get(conn, "k1") is None


def test_nearest_questions_current_index_only(db: ConnectionPool) -> None:
    with db.connection() as conn:
        cache_put(conn, "a", "old", "old close question", axis(0), "answered", {})
        cache_put(conn, "b", "iv1", "far question", axis(5), "answered", {})
        cache_put(conn, "c", "iv1", "close question", axis(0), "answered", {})
        cache_put(conn, "d", "iv1", "middle question", [0.7, 0.7] + [0.0] * 382, "answered", {})
        cache_put(conn, "e", "iv1", "unanswerable", axis(0), "not_found", {})
        got = nearest_questions(conn, axis(0), "iv1", n=2)
    assert got == ["close question", "middle question"]
