from psycopg_pool import ConnectionPool

from filings.db import apply_schema


def test_schema_applies_and_extension_present(db: ConnectionPool) -> None:
    apply_schema(db)
    apply_schema(db)
    with db.connection() as conn:
        row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    assert row is not None
    assert row[0].startswith("0.8")
