"""Write eval/results.md: the retrieval table (run now) + answer tables (from DATA_DIR files).

python -m eval.report
"""

import json
import os
from pathlib import Path

import httpx
import psycopg

from eval.answers import data_dir, read_jsonl
from eval.golden import load_golden
from eval.retrieval import DEFAULT_DSN, GOLDEN, evaluate, table
from filings.embed import llama_embedder

RESULTS = Path(__file__).parent / "results.md"


def _frac(hits: int, total: int) -> str:
    return f"{hits}/{total}"


def render(
    items: list[dict],
    retrieval: dict[str, dict],
    answers: dict[str, list[dict]],
    judged: dict[str, list[dict]],
    calibration: dict | None,
) -> str:
    kinds = {i["id"]: i["type"] for i in items}
    out = ["# Eval results", "", "## Retrieval", ""]
    out.append(table(retrieval) if retrieval else "No retrieval run.")
    out += ["", "## Answers", ""]
    if not answers:
        out.append("No answer runs yet.")
    else:
        out.append(
            "| config | rows | answered | no cited answer | not found (unanswerable)"
            " | judge faithful | judge correct |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for config, rows in answers.items():
            answerable = [r for r in rows if kinds.get(r["id"]) != "unanswerable"]
            unanswerable = [r for r in rows if kinds.get(r["id"]) == "unanswerable"]
            verdicts = judged.get(config, [])
            cells = [
                config,
                str(len(rows)),
                _frac(sum(r["status"] == "answered" for r in answerable), len(answerable)),
                _frac(sum(r["status"] == "no_cited_answer" for r in answerable), len(answerable)),
                _frac(sum(r["status"] == "not_found" for r in unanswerable), len(unanswerable)),
                _frac(sum(v["faithful"] for v in verdicts), len(verdicts)),
                _frac(sum(v["correct"] for v in verdicts), len(verdicts)),
            ]
            out.append("| " + " | ".join(cells) + " |")
    out += ["", "## Judge calibration", ""]
    if calibration:
        out.append(
            f"Judge vs human labels on {calibration['n']} answers: "
            f"faithful {calibration['faithful']}, correct {calibration['correct']}."
        )
    else:
        out.append("No calibration yet.")
    return "\n".join(out) + "\n"


def main() -> None:
    items = load_golden(GOLDEN)
    embed_url = os.environ.get("EMBED_URL") or "http://127.0.0.1:8080"
    with psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_DSN)) as conn:
        retrieval = evaluate(conn, items, llama_embedder(embed_url, httpx.Client(timeout=30.0)))
    raw = data_dir()
    answers = {c: read_jsonl(raw / f"answers-{c}.jsonl") for c in ("vector", "hybrid")}
    judged = {c: read_jsonl(raw / f"judge-{c}.jsonl") for c in ("vector", "hybrid")}
    calibration_file = raw / "calibration.json"
    calibration = json.loads(calibration_file.read_text()) if calibration_file.exists() else None
    answers = {c: rows for c, rows in answers.items() if rows}
    RESULTS.write_text(render(items, retrieval, answers, judged, calibration))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
