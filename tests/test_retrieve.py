import math
import random

import tiktoken
from psycopg import Connection
from psycopg_pool import ConnectionPool

from filings.retrieve import Filters, Hit, fill_context, retrieve, rrf

ENC = tiktoken.get_encoding("o200k_base")


def unit(rng: random.Random) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(384)]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def vec_text(v: list[float]) -> str:
    return "[" + ",".join(map(str, v)) + "]"


def insert(conn: Connection, rows: list[tuple[str, int, str, list[float]]]) -> list[int]:
    ids = []
    for ticker, year, text, v in rows:
        row = conn.execute(
            "INSERT INTO chunks (ticker, company, fiscal_year, item, url, char_start, char_end,"
            " text, embedding) VALUES (%s, %s, %s, '1A', 'https://sec.example/doc', 0, %s, %s,"
            " %s::vector) RETURNING id",
            (ticker, f"{ticker} Inc.", year, len(text), text, vec_text(v)),
        ).fetchone()
        assert row is not None
        ids.append(row[0])
    conn.commit()
    return ids


def text_of(n_tokens: int, word: str = " apple") -> str:
    text = word * n_tokens
    assert len(ENC.encode(text)) == n_tokens
    return text


def hit(chunk_id: int, text: str) -> Hit:
    return Hit(chunk_id, "AAPL", 2024, "7", "https://sec.example/doc", text, 0.0)


def test_rrf_merges_ranks() -> None:
    assert rrf([1, 2, 3], [3, 1]) == [1, 3, 2]


def test_vector_search_with_selective_filter_returns_k(db: ConnectionPool) -> None:
    rng = random.Random(7)
    tickers = [f"T{i:02d}" for i in range(29)]
    rows = [("ONE", 2024, f"one {i}", unit(rng)) for i in range(25)]
    rows += [(tickers[i % 29], 2024, f"other {i}", unit(rng)) for i in range(1975)]
    with db.connection() as conn:
        insert(conn, rows)
        conn.execute("ANALYZE chunks")
        # Force the HNSW path: a seq scan or a btree scan + sort would hide the post-filter
        # problem (D6). Without iterative scan this query returns 0 rows here.
        conn.execute("SET enable_seqscan = off")
        conn.execute("SET enable_bitmapscan = off")
        conn.execute("SET enable_sort = off")
        hits = retrieve(conn, "x", unit(rng), Filters(tickers=("ONE",)), mode="vector")
        conn.execute("RESET ALL")
    assert len(hits) == 20
    assert {h.ticker for h in hits} == {"ONE"}
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_fts_mode_ranks_exact_phrase_first(db: ConnectionPool) -> None:
    rng = random.Random(1)
    with db.connection() as conn:
        ids = insert(
            conn,
            [
                (
                    "AAPL",
                    2024,
                    "Supply of chips is tight. The chain of stores grew. "
                    "A disruption hit one plant.",
                    unit(rng),
                ),  # fmt: skip
                ("AAPL", 2024, "A supply chain disruption could hurt our margins.", unit(rng)),
                ("AAPL", 2024, "Revenue grew in services.", unit(rng)),
            ],
        )
        hits = retrieve(conn, "supply chain disruption", unit(rng), Filters(), mode="fts")
    assert [h.chunk_id for h in hits] == [ids[1], ids[0]]


def test_fts_matches_any_word_of_question(db: ConnectionPool) -> None:
    # A real question has words the passage lacks ("how", "issues", "affect").
    rng = random.Random(5)
    with db.connection() as conn:
        ids = insert(
            conn,
            [
                ("AAPL", 2024, "Revenue grew in services.", unit(rng)),
                ("AAPL", 2024, "A supply chain disruption could hurt our margins.", unit(rng)),
                ("AAPL", 2024, "Our margins were stable.", unit(rng)),
            ],
        )
        hits = retrieve(
            conn, "How did supply chain issues affect margins?", unit(rng), Filters(), mode="fts"
        )
    assert [h.chunk_id for h in hits] == [ids[1], ids[2]]


def test_filters_apply_to_fts(db: ConnectionPool) -> None:
    rng = random.Random(2)
    with db.connection() as conn:
        ids = insert(
            conn,
            [
                ("AAPL", 2023, "Services revenue grew.", unit(rng)),
                ("AAPL", 2024, "Services revenue grew.", unit(rng)),
                ("MSFT", 2024, "Services revenue grew.", unit(rng)),
            ],
        )
        hits = retrieve(
            conn, "services revenue", unit(rng), Filters(("AAPL",), (2024,)), mode="fts"
        )
    assert [h.chunk_id for h in hits] == [ids[1]]


def test_stopword_question_uses_vector_only(db: ConnectionPool) -> None:
    rng = random.Random(3)
    with db.connection() as conn:
        insert(conn, [("AAPL", 2024, f"text {i}", unit(rng)) for i in range(5)])
        q = unit(rng)
        vector = retrieve(conn, "what is it?", q, Filters(), mode="vector")
        hybrid = retrieve(conn, "what is it?", q, Filters(), mode="hybrid")
    assert len(vector) == 5
    assert [h.chunk_id for h in hybrid] == [h.chunk_id for h in vector]


def test_hybrid_adds_fts_only_hit(db: ConnectionPool) -> None:
    rng = random.Random(4)
    q = unit(rng)
    far = [-x for x in q]
    with db.connection() as conn:
        ids = insert(conn, [("AAPL", 2024, f"filler {i}", unit(rng)) for i in range(3)])
        ids += insert(conn, [("AAPL", 2024, "Goodwill impairment was recorded.", far)])
        hits = retrieve(conn, "goodwill impairment", q, Filters(), mode="hybrid", k=2)
    assert ids[3] in [h.chunk_id for h in hits]


def test_fill_context_stops_at_budget() -> None:
    ten = [hit(i, text_of(400)) for i in range(10)]
    assert [h.chunk_id for h in fill_context(ten)] == [0, 1, 2, 3, 4, 5]

    (only,) = fill_context([hit(99, text_of(2600))])
    assert only.chunk_id == 99
    assert len(ENC.encode(only.text)) == 2500
    assert text_of(2600).startswith(only.text)
