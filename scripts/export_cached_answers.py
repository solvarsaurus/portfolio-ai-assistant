"""Write web/public/cached-answers.json from the answer cache, for the sample questions.

Run after the samples were asked through the API:
    python -m scripts.export_cached_answers [eval/samples.json] [web/public/cached-answers.json]
Env: DATABASE_URL, GROQ_MODEL (the model the answers were cached under).
"""

import json
import os
import sys
from pathlib import Path

from psycopg import Connection

from filings.answer import cache_key, prompt_version
from filings.api import _index_version
from filings.cache import cache_get
from filings.config import DEFAULT_MODEL
from filings.db import connect
from filings.retrieve import Filters


def export(conn: Connection, samples: list[dict], model_id: str) -> dict:
    """Every sample must be cached under the current index, prompt and model, else exit."""
    index_version = _index_version(conn)
    if index_version is None:
        raise SystemExit("no index: index_meta has no index_version")
    answers, missing = [], []
    for s in samples:
        f = Filters(tuple(s["tickers"]), tuple(s["years"]))
        body = cache_get(
            conn, cache_key(s["question"], f, index_version, prompt_version(), model_id)
        )
        if body is None:
            missing.append(s["question"])
        else:
            answers.append(
                {"question": s["question"], "tickers": s["tickers"], "years": s["years"], **body}
            )
    if missing:
        raise SystemExit(f"not in the answer cache: {missing}")
    return {"index_version": index_version, "answers": answers}


def main() -> None:
    samples_path = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/samples.json")
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "web/public/cached-answers.json")
    pool = connect(os.environ["DATABASE_URL"])
    with pool.connection() as conn:
        samples = json.loads(samples_path.read_text())
        out = export(conn, samples, os.environ.get("GROQ_MODEL") or DEFAULT_MODEL)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{len(out['answers'])} answers -> {out_path}")


if __name__ == "__main__":
    main()
