import os
from collections.abc import Iterator

import pytest
from psycopg_pool import ConnectionPool

from filings.db import apply_schema, connect

TEST_DSN = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:5433/filings"
)


@pytest.fixture(scope="session")
def pool() -> Iterator[ConnectionPool]:
    p = connect(TEST_DSN)
    apply_schema(p)
    yield p
    p.close()


@pytest.fixture
def db(pool: ConnectionPool) -> ConnectionPool:
    with pool.connection() as conn:
        conn.execute("TRUNCATE chunks, index_meta, answers, llm_budget RESTART IDENTITY")
    return pool
