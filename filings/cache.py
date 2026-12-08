"""Answer cache in Postgres. Only checked answers are stored."""

from psycopg import Connection
from psycopg.types.json import Jsonb

from filings.retrieve import vector_literal

CACHEABLE = {"answered", "not_found"}


def cache_get(conn: Connection, key: str) -> dict | None:
    row = conn.execute("SELECT body FROM answers WHERE key = %s", (key,)).fetchone()
    return None if row is None else row[0]


def cache_put(
    conn: Connection,
    key: str,
    index_version: str,
    question: str,
    q_vec: list[float],
    status: str,
    body: dict,
) -> None:
    if status not in CACHEABLE:
        raise ValueError(f"status {status!r} is not cacheable")
    conn.execute(
        "INSERT INTO answers (key, index_version, question, q_embedding, status, body)"
        " VALUES (%s, %s, %s, %s::vector, %s, %s) ON CONFLICT (key) DO NOTHING",
        (key, index_version, question, vector_literal(q_vec), status, Jsonb(body)),
    )
    conn.commit()


def nearest_questions(
    conn: Connection, q_vec: list[float], index_version: str, n: int = 3
) -> list[str]:
    """Closest answered questions of the current index (a seq scan: a few hundred rows)."""
    rows = conn.execute(
        "SELECT question FROM answers WHERE index_version = %s AND status = 'answered'"
        " ORDER BY q_embedding <=> %s::vector LIMIT %s",
        (index_version, vector_literal(q_vec), n),
    ).fetchall()
    return [r[0] for r in rows]
