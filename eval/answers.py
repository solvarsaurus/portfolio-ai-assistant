"""Answer eval (resumable), LLM judge and judge calibration.

python -m eval.answers --config vector|hybrid     # appends to $DATA_DIR/eval/answers-<config>.jsonl
python -m eval.answers --judge                    # $DATA_DIR/eval/judge-<config>.jsonl
python -m eval.answers --export-calibration 20    # $DATA_DIR/eval/calibration.csv for a human
python -m eval.answers --import-calibration FILE  # agreement -> $DATA_DIR/eval/calibration.json

Raw outputs stay in DATA_DIR; only eval/results.md is committed.
"""

import argparse
import csv
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx
import psycopg

from eval.golden import load_golden
from eval.retrieval import GOLDEN
from filings.answer import ANSWER_SCHEMA, build_messages, check_answer
from filings.db import connect
from filings.embed import Embedder, embed_query, llama_embedder
from filings.llm import (
    LLM,
    BudgetExhausted,
    GroqLLM,
    Invalid,
    Ok,
    Upstream429,
    UpstreamError,
    groq_client,
)
from filings.retrieve import Filters, fill_context, retrieve

ANSWER_KEY = "p1"  # the demo's own key (D3): eval and demo share one daily slice
JUDGE_KEY = "judge"  # the 20b pool (D8)
JUDGE_MODEL = "openai/gpt-oss-20b"
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "correct": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["faithful", "correct", "reason"],
    "additionalProperties": False,
}
JUDGE_PROMPT = (
    "You grade an answer about a 10-K filing.\n"
    "faithful: every claim in the answer is supported by the excerpts.\n"
    "correct: the answer agrees with the reference answer.\n"
    'Reply as JSON: {"faithful": bool, "correct": bool, "reason": string}.'
)
RESUME_LINE = "Daily token budget used: resume tomorrow."

Log = Callable[[str], None]
Sleep = Callable[[float], None]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _complete(llm: LLM, messages: list[dict], schema: dict, key: str, sleep: Sleep):
    """Call until the result is not a 429 (A10: evals wait, they do not fail)."""
    while True:
        result = llm.complete(messages, schema, key, 1000)
        if not isinstance(result, Upstream429):
            return result
        sleep(result.retry_after_s)


def run_answers(
    items: list[dict],
    mode: Literal["vector", "hybrid"],
    conn: psycopg.Connection,
    embedder: Embedder,
    llm: LLM,
    out: Path,
    sleep: Sleep = time.sleep,
    log: Log = print,
) -> None:
    done = {r["id"] for r in read_jsonl(out)}
    for item in items:
        if item["id"] in done:
            continue
        q = item["question"]
        filters = Filters(tuple(item["tickers"]), tuple(item["years"]))
        hits = fill_context(retrieve(conn, q, embed_query(embedder, q), filters, mode=mode))
        result = _complete(llm, build_messages(q, hits), ANSWER_SCHEMA, ANSWER_KEY, sleep)
        match result:
            case BudgetExhausted():
                log(RESUME_LINE)
                return
            case UpstreamError(reason=reason):
                log(f"{item['id']}: upstream error ({reason}); retried on the next run")
                continue
            case Invalid():
                status, data, tokens = "no_cited_answer", {}, None
            case Ok(data=data, tokens=tokens):
                status = check_answer(data, len(hits))
        row = {
            "id": item["id"],
            "config": mode,
            "status": status,
            "answer": data.get("answer"),
            "cited_ids": data.get("cited_ids", []),
            "chunk_ids": [h.chunk_id for h in hits],
            "context": [h.text for h in hits],
            "tokens": tokens,
        }
        _append(out, row)
    log(f"done: {len(read_jsonl(out))} rows in {out.name}")


def run_judge(
    items: list[dict],
    answers: Path,
    judged: Path,
    llm: LLM,
    sleep: Sleep = time.sleep,
    log: Log = print,
) -> None:
    """Judge answered rows only. not_found is scored by code (not_found_rate)."""
    by_id = {i["id"]: i for i in items}
    done = {r["id"] for r in read_jsonl(judged)}
    for row in read_jsonl(answers):
        if row["status"] != "answered" or row["id"] in done:
            continue
        item = by_id[row["id"]]
        excerpts = "\n\n".join(f"[{n}] {t}" for n, t in enumerate(row["context"], start=1))
        messages = [
            {"role": "system", "content": JUDGE_PROMPT},
            {
                "role": "user",
                "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {item['question']}\n"
                f"Reference answer: {item['reference_answer']}\nAnswer: {row['answer']}",
            },
        ]
        result = _complete(llm, messages, JUDGE_SCHEMA, JUDGE_KEY, sleep)
        if isinstance(result, BudgetExhausted):
            log(RESUME_LINE)
            return
        if not isinstance(result, Ok):
            log(f"{row['id']}: judge failed ({result}); retried on the next run")
            continue
        _append(judged, {"id": row["id"], **result.data})


def not_found_rate(rows: list[dict], items: list[dict]) -> float | None:
    unanswerable = {i["id"] for i in items if i["type"] == "unanswerable"}
    scored = [r for r in rows if r["id"] in unanswerable]
    if not scored:
        return None
    return sum(r["status"] == "not_found" for r in scored) / len(scored)


CALIBRATION_FIELDS = [
    "id",
    "question",
    "reference_answer",
    "answer",
    "judge_faithful",
    "judge_correct",
    "andy_faithful",
    "andy_correct",
]


def export_calibration(
    items: list[dict], answers: Path, judged: Path, n: int, out_csv: Path
) -> None:
    by_id = {i["id"]: i for i in items}
    answer_by_id = {r["id"]: r["answer"] for r in read_jsonl(answers)}
    rows = sorted(read_jsonl(judged), key=lambda r: r["id"])[:n]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CALIBRATION_FIELDS)
        writer.writeheader()
        for r in rows:
            item = by_id[r["id"]]
            writer.writerow(
                {
                    "id": r["id"],
                    "question": item["question"],
                    "reference_answer": item["reference_answer"],
                    "answer": answer_by_id.get(r["id"], ""),
                    "judge_faithful": "yes" if r["faithful"] else "no",
                    "judge_correct": "yes" if r["correct"] else "no",
                    "andy_faithful": "",
                    "andy_correct": "",
                }
            )


def import_calibration(sheet: Path, log: Log = print) -> dict:
    with sheet.open() as f:
        rows = [r for r in csv.DictReader(f) if r["andy_faithful"] and r["andy_correct"]]
    n = len(rows)
    faithful = sum(r["judge_faithful"] == r["andy_faithful"].strip().lower() for r in rows)
    correct = sum(r["judge_correct"] == r["andy_correct"].strip().lower() for r in rows)
    result = {"n": n, "faithful": f"{faithful}/{n}", "correct": f"{correct}/{n}"}
    log(f"judge agreement with human labels: faithful {faithful}/{n}, correct {correct}/{n}")
    return result


def data_dir() -> Path:
    value = os.environ.get("DATA_DIR", "").strip()
    if not value:
        raise SystemExit("DATA_DIR is not set")
    return Path(value) / "eval"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.answers")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", choices=["vector", "hybrid"])
    group.add_argument("--judge", action="store_true")
    group.add_argument("--export-calibration", type=int, metavar="N")
    group.add_argument("--import-calibration", type=Path, metavar="CSV")
    args = parser.parse_args(argv)
    out = data_dir()
    items = load_golden(GOLDEN)

    if args.import_calibration:
        result = import_calibration(args.import_calibration)
        (out / "calibration.json").write_text(json.dumps(result))
        return
    if args.export_calibration:
        export_calibration(
            items, out / "answers-hybrid.jsonl", out / "judge-hybrid.jsonl",
            args.export_calibration, out / "calibration.csv",
        )  # fmt: skip
        return

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("GROQ_API_KEY is not set")
    pool = connect(os.environ["DATABASE_URL"])
    if args.judge:
        judge = GroqLLM(groq_client(api_key), pool, JUDGE_MODEL, {JUDGE_KEY: 180000})
        for config in ("vector", "hybrid"):
            run_judge(items, out / f"answers-{config}.jsonl", out / f"judge-{config}.jsonl", judge)
        return
    daily = int(os.environ.get("P1_DAILY_TOKENS") or 90000)
    model = os.environ.get("GROQ_MODEL") or "openai/gpt-oss-120b"
    llm = GroqLLM(groq_client(api_key), pool, model, {ANSWER_KEY: daily})
    embed_url = os.environ.get("EMBED_URL") or "http://127.0.0.1:8080"
    embedder = llama_embedder(embed_url, httpx.Client(timeout=30.0))
    with pool.connection() as conn:
        run_answers(items, args.config, conn, embedder, llm, out / f"answers-{args.config}.jsonl")


if __name__ == "__main__":
    main()
