import os
import subprocess
import sys
from pathlib import Path

import pytest

from eval.golden import is_relevant, load_golden, mrr, recall_at_k, summarize
from eval.retrieval import FIXTURE_GOLDEN, fixture_chunks
from filings.retrieve import Hit
from tests.conftest import TEST_DSN

ROOT = Path(__file__).parent.parent.parent


def hit(ticker: str, year: int, item: str, text: str) -> Hit:
    return Hit(0, ticker, year, item, "https://example.com", text, 0.0)


@pytest.mark.parametrize(("size", "overlap"), [(400, 50), (320, 40), (60, 8)])
def test_relevance_survives_rechunking(size: int, overlap: int) -> None:
    hits = [
        hit(doc["ticker"], doc["fiscal_year"], c.item, c.text)
        for doc, c in fixture_chunks(size, overlap)
    ]
    for item in load_golden(FIXTURE_GOLDEN):
        for exp in item["expected"]:
            assert any(is_relevant(h, exp) for h in hits), (size, item["id"], exp["phrase"])


def test_relevance_needs_same_ticker_year_item() -> None:
    exp = {"ticker": "ACME", "year": 2024, "item": "7", "phrase": "$520 million"}
    assert is_relevant(hit("ACME", 2024, "7", "Revenue was $520 million."), exp)
    assert not is_relevant(hit("ACME", 2023, "7", "Revenue was $520 million."), exp)
    assert not is_relevant(hit("ACME", 2024, "8", "Revenue was $520 million."), exp)
    assert not is_relevant(hit("BOLT", 2024, "7", "Revenue was $520 million."), exp)
    assert not is_relevant(hit("ACME", 2024, "7", "Revenue was $410 million."), exp)


def test_recall_and_mrr_values() -> None:
    expected = [
        {"ticker": "ACME", "year": 2024, "item": "7", "phrase": "alpha"},
        {"ticker": "ACME", "year": 2024, "item": "7", "phrase": "omega"},
    ]
    ranked = [hit("ACME", 2024, "7", f"noise {i}") for i in range(3)]
    ranked += [hit("ACME", 2024, "7", "the alpha fact")]
    ranked += [hit("ACME", 2024, "7", f"noise {i}") for i in range(4, 8)]
    ranked += [hit("ACME", 2024, "7", "the omega fact")]  # rank 9: outside top 8
    assert recall_at_k(ranked, expected, 8) == 0.5
    assert recall_at_k(ranked, expected, 9) == 1.0
    assert mrr(ranked, expected) == 0.25
    assert mrr(ranked[:3], expected) == 0.0


def test_unanswerable_excluded_from_retrieval_metrics() -> None:
    good = hit("ACME", 2024, "7", "the alpha fact")
    items = [
        {"id": "a", "expected": [{"ticker": "ACME", "year": 2024, "item": "7", "phrase": "alpha"}]},
        {"id": "u", "expected": []},
    ]
    row = summarize(items, {"a": [good], "u": []})
    assert row["n"] == 1
    assert row["recall_ctx"] == 1.0
    assert row["recall_20"] == 1.0
    assert row["mrr"] == 1.0


def test_fixture_eval_runs_without_api_key() -> None:
    env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
    env["DATABASE_URL"] = TEST_DSN
    result = subprocess.run(
        [sys.executable, "-m", "eval.retrieval", "--fixture"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    rows = [line for line in result.stdout.splitlines() if line.startswith("| ")]
    assert [r.split("|")[1].strip() for r in rows[1:]] == ["vector", "fts", "hybrid"]
