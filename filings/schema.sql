CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id bigserial PRIMARY KEY,
    ticker text NOT NULL,
    company text NOT NULL,
    fiscal_year int NOT NULL,
    item text NOT NULL,
    url text NOT NULL,
    char_start int NOT NULL,
    char_end int NOT NULL,
    text text NOT NULL,
    embedding vector(384),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_ticker_year ON chunks (ticker, fiscal_year);

CREATE TABLE IF NOT EXISTS index_meta (
    key text PRIMARY KEY,
    value text NOT NULL
);

-- No vector index: a few hundred rows, a sequential scan is enough.
CREATE TABLE IF NOT EXISTS answers (
    key text PRIMARY KEY,
    index_version text NOT NULL,
    question text NOT NULL,
    q_embedding vector(384),
    status text NOT NULL,
    body jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS llm_budget (
    budget_key text NOT NULL,
    day date NOT NULL,
    used int NOT NULL DEFAULT 0,
    PRIMARY KEY (budget_key, day)
);
