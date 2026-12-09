"""Retrieval eval: recall and MRR for vector, fts and hybrid.

python -m eval.retrieval             # real golden set + real index + EMBED_URL embedder
python -m eval.retrieval --fixture   # tiny fixture corpus, hash embedder: no API key, no model
"""

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path

import httpx
import psycopg

from eval.golden import load_golden, summarize
from filings.db import SCHEMA
from filings.embed import Embedder, embed_query, llama_embedder
from filings.retrieve import Filters, retrieve, vector_literal
from ingest.chunk import Chunk, chunk
from ingest.parse import split_items

HERE = Path(__file__).parent
FIXTURE_CORPUS = HERE / "fixture" / "corpus.json"
FIXTURE_GOLDEN = HERE / "fixture" / "golden.jsonl"
GOLDEN = HERE / "golden.jsonl"
MODES = ("vector", "fts", "hybrid")
DEFAULT_DSN = "postgresql://postgres:postgres@127.0.0.1:5433/filings"


def hash_embedder(texts: list[str]) -> list[list[float]]:
    """Deterministic bag-of-words vectors (feature hashing). Fixture only: not a real model."""
    out = []
    for text in texts:
        v = [0.0] * 384
        for word in re.findall(r"[a-z0-9$%.,]+", text.lower()):
            h = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big")
            v[h % 384] += 1.0 if h & 1 << 31 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / norm for x in v])
    return out


def fixture_chunks(size: int = 60, overlap: int = 8) -> list[tuple[dict, Chunk]]:
    out = []
    for doc in json.loads(FIXTURE_CORPUS.read_text()):
        sections = split_items(doc["text"]) or [None]
        out += [(doc, c) for s in sections for c in chunk(doc["text"], s, size, overlap)]
    return out


def load_fixture(conn: psycopg.Connection, size: int = 60, overlap: int = 8) -> None:
    """Load the fixture into a TEMP `chunks` table. It shadows the real table for this session
    only, so the real index is never touched."""
    conn.execute(SCHEMA.read_text())  # type: ignore[arg-type]  # LIKE needs public.chunks
    conn.execute("CREATE TEMP TABLE chunks (LIKE public.chunks INCLUDING ALL EXCLUDING DEFAULTS)")
    pairs = fixture_chunks(size, overlap)
    vectors = hash_embedder([c.text for _, c in pairs])
    for chunk_id, ((doc, c), v) in enumerate(zip(pairs, vectors, strict=True), start=1):
        conn.execute(
            "INSERT INTO chunks (id, ticker, company, fiscal_year, item, url, char_start,"
            " char_end, text, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
            (chunk_id, doc["ticker"], doc["company"], doc["fiscal_year"], c.item, doc["url"],
             c.char_start, c.char_end, c.text, vector_literal(v)),
        )  # fmt: skip
    conn.commit()


def evaluate(conn: psycopg.Connection, items: list[dict], embedder: Embedder) -> dict[str, dict]:
    vectors = {i["id"]: embed_query(embedder, i["question"]) for i in items}
    results = {}
    for mode in MODES:
        ranked = {
            i["id"]: retrieve(
                conn,
                i["question"],
                vectors[i["id"]],
                Filters(tuple(i["tickers"]), tuple(i["years"])),
                mode=mode,
            )
            for i in items
        }
        results[mode] = summarize(items, ranked)
    return results


def table(results: dict[str, dict]) -> str:
    lines = ["| mode | n | recall@ctx | recall@20 | MRR |", "|---|---|---|---|---|"]
    for mode, r in results.items():
        lines.append(
            f"| {mode} | {r['n']} | {r['recall_ctx']:.3f} | {r['recall_20']:.3f} | {r['mrr']:.3f} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.retrieval")
    parser.add_argument("--fixture", action="store_true", help="tiny corpus, no model needed")
    args = parser.parse_args(argv)
    with psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_DSN)) as conn:
        if args.fixture:
            load_fixture(conn)
            items, embedder = load_golden(FIXTURE_GOLDEN), hash_embedder
        else:
            embed_url = os.environ.get("EMBED_URL") or "http://127.0.0.1:8080"
            items = load_golden(GOLDEN)
            embedder = llama_embedder(embed_url, httpx.Client(timeout=30.0))
        print(table(evaluate(conn, items, embedder)))


if __name__ == "__main__":
    main()
