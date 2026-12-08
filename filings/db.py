from pathlib import Path

from psycopg_pool import ConnectionPool

SCHEMA = Path(__file__).with_name("schema.sql")


def connect(dsn: str) -> ConnectionPool:
    return ConnectionPool(dsn, min_size=1, max_size=4, open=True)


def apply_schema(pool: ConnectionPool) -> None:
    """Create the tables and indexes. Safe to run again (IF NOT EXISTS everywhere)."""
    with pool.connection() as conn:
        conn.execute(SCHEMA.read_text())  # type: ignore[arg-type]  # trusted local file
