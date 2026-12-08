"""Golden set items and retrieval metrics.

Item (JSONL): {id, question, type, tickers, years, expected: [{ticker, year, item, phrase}],
reference_answer}. A hit is relevant to an expected entry when ticker, year and item match and
its text contains the phrase, so relevance survives re-chunking (D7).
"""

import json
from pathlib import Path

from filings.retrieve import Hit, fill_context


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_relevant(hit: Hit, exp: dict) -> bool:
    return (
        hit.ticker == exp["ticker"]
        and hit.fiscal_year == exp["year"]
        and hit.item == exp["item"]
        and exp["phrase"] in hit.text
    )


def recall_at_k(hits: list[Hit], expected: list[dict], k: int) -> float:
    """Share of expected entries found in the top k hits."""
    top = hits[:k]
    return sum(any(is_relevant(h, e) for h in top) for e in expected) / len(expected)


def mrr(hits: list[Hit], expected: list[dict]) -> float:
    for rank, h in enumerate(hits, start=1):
        if any(is_relevant(h, e) for e in expected):
            return 1.0 / rank
    return 0.0


def summarize(items: list[dict], ranked: dict[str, list[Hit]]) -> dict:
    """Mean metrics over answerable items. recall_ctx = recall of the hits that fit the context."""
    scored = [i for i in items if i["expected"]]
    rows = []
    for item in scored:
        hits, exp = ranked[item["id"]], item["expected"]
        ctx = fill_context(hits)
        rows.append((recall_at_k(ctx, exp, len(ctx)), recall_at_k(hits, exp, 20), mrr(hits, exp)))
    n = len(rows)
    mean = [sum(col) / n if n else 0.0 for col in zip(*rows, strict=True)] if n else [0.0] * 3
    return {"n": n, "recall_ctx": mean[0], "recall_20": mean[1], "mrr": mean[2]}
