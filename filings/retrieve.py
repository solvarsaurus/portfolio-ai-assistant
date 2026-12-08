"""Hybrid retrieval: pgvector + Postgres full-text, merged with reciprocal rank fusion."""

from dataclasses import dataclass, replace
from typing import Any, Literal, LiteralString

from psycopg import Connection

from filings.tokens import ENC

RRF_K = 60


@dataclass(frozen=True)
class Filters:
    tickers: tuple[str, ...] = ()
    years: tuple[int, ...] = ()


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    ticker: str
    fiscal_year: int
    item: str
    url: str
    text: str
    score: float


def vector_literal(v: list[float]) -> str:
    return "[" + ",".join(map(str, v)) + "]"


def _rrf_scores(*ranked: list[int], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ids in ranked:
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def rrf(*ranked: list[int], k: int = RRF_K) -> list[int]:
    scores = _rrf_scores(*ranked, k=k)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


def _where(filters: Filters) -> tuple[LiteralString, list[Any]]:
    sql: LiteralString = ""
    params: list[Any] = []
    if filters.tickers:
        sql += " AND ticker = ANY(%s)"
        params.append(list(filters.tickers))
    if filters.years:
        sql += " AND fiscal_year = ANY(%s)"
        params.append(list(filters.years))
    return sql, params


def _vector(conn: Connection, q_vec: list[float], filters: Filters, k: int) -> list[tuple]:
    where, params = _where(filters)
    with conn.transaction():
        # HNSW filters after the scan; iterative scan keeps going until k rows pass (D6).
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        return conn.execute(
            "WITH r AS MATERIALIZED ("
            " SELECT id, embedding <=> %s::vector AS d FROM chunks"
            " WHERE embedding IS NOT NULL" + where + " ORDER BY d LIMIT %s"
            ") SELECT id, 1 - d FROM r ORDER BY d",  # relaxed_order: re-sort the result
            [vector_literal(q_vec), *params, k],
        ).fetchall()


def _fts(conn: Connection, q_text: str, filters: Filters, k: int) -> list[tuple]:
    # Any word matches (OR): a real question has words the passage lacks. Rank by the
    # all-words score first (0 unless every word is present; rewards words close
    # together), then by the any-word score. Stop words drop out -> empty query.
    where, params = _where(filters)
    return conn.execute(
        "SELECT id, ts_rank_cd(tsv, s.o) AS r FROM chunks,"
        " (SELECT a, replace(a::text, '&', '|')::tsquery AS o"
        "  FROM plainto_tsquery('english', %s) a) s"
        " WHERE tsv @@ s.o" + where + " ORDER BY ts_rank_cd(tsv, s.a) DESC, r DESC, id LIMIT %s",
        [q_text, *params, k],
    ).fetchall()


def retrieve(
    conn: Connection,
    q_text: str,
    q_vec: list[float],
    filters: Filters,
    mode: Literal["vector", "fts", "hybrid"] = "hybrid",
    k: int = 20,
) -> list[Hit]:
    if mode == "vector":
        scored = _vector(conn, q_vec, filters, k)
    elif mode == "fts":
        scored = _fts(conn, q_text, filters, k)
    else:
        vec_ids = [r[0] for r in _vector(conn, q_vec, filters, k)]
        fts_ids = [r[0] for r in _fts(conn, q_text, filters, k)]
        scores = _rrf_scores(vec_ids, fts_ids)
        scored = [(i, scores[i]) for i in rrf(vec_ids, fts_ids)[:k]]
    if not scored:
        return []
    rows = conn.execute(
        "SELECT id, ticker, fiscal_year, item, url, text FROM chunks WHERE id = ANY(%s)",
        ([r[0] for r in scored],),
    ).fetchall()
    by_id = {row[0]: row for row in rows}
    return [Hit(*by_id[chunk_id], score=float(score)) for chunk_id, score in scored]


def fill_context(hits: list[Hit], budget_tokens: int = 2500) -> list[Hit]:
    """Take ranked hits until the token budget is full. A first hit over budget is cut."""
    out: list[Hit] = []
    used = 0
    for h in hits:
        tokens = ENC.encode(h.text)
        if used + len(tokens) <= budget_tokens:
            out.append(h)
            used += len(tokens)
        elif not out:
            return [replace(h, text=ENC.decode(tokens[:budget_tokens]))]
        else:
            break
    return out
