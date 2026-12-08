"""Prompt, cache key and citation checks for one answer."""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from filings.retrieve import Filters, Hit

PROMPT = Path(__file__).with_name("prompt.txt").read_text()
NOT_FOUND = "Not found in the indexed filings."
QUOTE_CHARS = 300
MARKER = re.compile(r"\[(\d+)\]")
FENCE = re.compile(r"</?question>", re.IGNORECASE)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "cited_ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "cited_ids"],
    "additionalProperties": False,
}

Verdict = Literal["answered", "not_found", "no_cited_answer"]


@dataclass(frozen=True)
class Citation:
    n: int
    ticker: str
    year: int
    item: str
    url: str
    quote: str


def normalize_question(q: str) -> str:
    s = " ".join(unicodedata.normalize("NFKC", q).lower().split())
    return s.rstrip("?!. ")


def prompt_version() -> str:
    return hashlib.sha256(PROMPT.encode()).hexdigest()[:12]


def cache_key(q: str, f: Filters, index_version: str, prompt_version: str, model_id: str) -> str:
    parts = [
        normalize_question(q),
        sorted(t.upper() for t in f.tickers),
        sorted(f.years),
        index_version,
        prompt_version,
        model_id,
    ]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    excerpts = "\n\n".join(
        f"[{n}] ({h.ticker}, fiscal {h.fiscal_year}, Item {h.item})\n{h.text}"
        for n, h in enumerate(hits, start=1)
    )
    fenced = FENCE.sub(" ", question)  # the question cannot close its own fence
    return [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\n<question>{fenced}</question>"},
    ]


def check_answer(data: dict, k: int) -> Verdict:
    answer = data["answer"].strip()
    cited = data["cited_ids"]
    if answer == NOT_FOUND and not cited:
        return "not_found"
    markers = {int(m) for m in MARKER.findall(answer)}
    if markers and all(1 <= m <= k for m in markers) and markers == set(cited):
        return "answered"
    return "no_cited_answer"


def _quote(text: str) -> str:
    if len(text) <= QUOTE_CHARS:
        return text
    cut = text[:QUOTE_CHARS]
    space = cut.rfind(" ")
    return cut[:space].rstrip() if space > 0 else cut


def build_citations(data: dict, hits: list[Hit]) -> list[Citation]:
    """Citation fields come from the chunk rows, never from LLM text."""
    out = []
    for n in sorted(set(data["cited_ids"])):
        h = hits[n - 1]
        out.append(Citation(n, h.ticker, h.fiscal_year, h.item, h.url, _quote(h.text)))
    return out
