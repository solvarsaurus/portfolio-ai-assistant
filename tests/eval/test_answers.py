import csv
import json
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from eval.answers import (
    export_calibration,
    import_calibration,
    not_found_rate,
    read_jsonl,
    run_answers,
    run_judge,
)
from eval.golden import load_golden
from eval.retrieval import FIXTURE_GOLDEN, hash_embedder, load_fixture
from filings.answer import NOT_FOUND
from filings.llm import BudgetExhausted, LLMResult, Ok, ScriptedLLM, Upstream429
from tests.conftest import TEST_DSN

ITEMS = load_golden(FIXTURE_GOLDEN)


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """Own connection: the fixture corpus lives in a TEMP table that must not leak to the pool."""
    with psycopg.connect(TEST_DSN) as c:
        load_fixture(c)
        yield c


def ok(answer: str = "It grew [1].", ids: tuple[int, ...] = (1,)) -> Ok:
    return Ok(data={"answer": answer, "cited_ids": list(ids)}, tokens=3000)


def run(
    conn: psycopg.Connection, out: Path, responses: list[LLMResult], items=ITEMS[:3]
) -> tuple[ScriptedLLM, list[float], list[str]]:
    llm, sleeps, logs = ScriptedLLM(list(responses)), [], []
    run_answers(
        items, "hybrid", conn, hash_embedder, llm, out, sleep=sleeps.append, log=logs.append
    )
    return llm, sleeps, logs


def test_answer_eval_writes_one_row_per_item(conn: psycopg.Connection, tmp_path: Path) -> None:
    out = tmp_path / "answers-hybrid.jsonl"
    run(conn, out, [ok(), ok(NOT_FOUND, ()), ok("No marker.", ())])
    rows = read_jsonl(out)
    assert [r["id"] for r in rows] == ["f01", "f02", "f03"]
    assert [r["status"] for r in rows] == ["answered", "not_found", "no_cited_answer"]
    assert rows[0]["config"] == "hybrid"
    assert rows[0]["context"] and rows[0]["tokens"] == 3000


def test_answer_eval_resumes(conn: psycopg.Connection, tmp_path: Path) -> None:
    out = tmp_path / "answers-hybrid.jsonl"
    run(conn, out, [ok(), ok()], items=ITEMS[:2])
    llm, _, _ = run(conn, out, [ok()], items=ITEMS[:3])
    assert len(llm.calls) == 1
    assert [r["id"] for r in read_jsonl(out)] == ["f01", "f02", "f03"]


def test_answer_eval_stops_on_budget(conn: psycopg.Connection, tmp_path: Path) -> None:
    out = tmp_path / "answers-hybrid.jsonl"
    llm, _, logs = run(conn, out, [ok(), BudgetExhausted()])
    assert len(llm.calls) == 2
    assert [r["id"] for r in read_jsonl(out)] == ["f01"]
    assert any("resume tomorrow" in line for line in logs)


def test_answer_eval_waits_on_429(conn: psycopg.Connection, tmp_path: Path) -> None:
    out = tmp_path / "answers-hybrid.jsonl"
    llm, sleeps, _ = run(conn, out, [Upstream429(5), ok()], items=ITEMS[:1])
    assert sleeps == [5]
    assert len(llm.calls) == 2
    assert [r["id"] for r in read_jsonl(out)] == ["f01"]


def test_not_found_rate_on_unanswerable() -> None:
    rows = [
        {"id": "f09", "status": "not_found"},
        {"id": "f10", "status": "answered"},
        {"id": "f01", "status": "not_found"},  # answerable: not counted
    ]
    assert not_found_rate(rows, ITEMS) == 0.5
    assert not_found_rate([], ITEMS) is None


def test_judge_runs_on_answered_rows_only(tmp_path: Path) -> None:
    answers = tmp_path / "answers-hybrid.jsonl"
    rows = [
        {"id": "f01", "status": "answered", "answer": "1,450 [1].", "context": ["x"]},
        {"id": "f09", "status": "not_found", "answer": NOT_FOUND, "context": []},
    ]
    answers.write_text("".join(json.dumps(r) + "\n" for r in rows))
    judged = tmp_path / "judge-hybrid.jsonl"
    verdict = Ok(data={"faithful": True, "correct": False, "reason": "r"}, tokens=500)
    llm = ScriptedLLM([verdict])
    run_judge(ITEMS, answers, judged, llm, sleep=lambda s: None, log=lambda s: None)
    (call,) = llm.calls
    assert call["budget_key"] == "judge"
    assert read_jsonl(judged) == [{"id": "f01", "faithful": True, "correct": False, "reason": "r"}]


def test_judge_agreement(tmp_path: Path) -> None:
    items = [{"id": f"q{i}", "question": f"q{i}?", "reference_answer": "ref"} for i in range(20)]
    answers, judged = tmp_path / "a.jsonl", tmp_path / "j.jsonl"
    answers.write_text(
        "".join(json.dumps({"id": i["id"], "answer": "a [1]."}) + "\n" for i in items)
    )
    judged.write_text(
        "".join(
            json.dumps({"id": i["id"], "faithful": True, "correct": True, "reason": ""}) + "\n"
            for i in items
        )
    )
    sheet = tmp_path / "calibration.csv"
    export_calibration(items, answers, judged, 20, sheet)
    with sheet.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20
    for n, row in enumerate(rows):  # Andy disagrees on 3 faithful and 5 correct labels
        row["andy_faithful"] = "no" if n < 3 else "yes"
        row["andy_correct"] = "no" if n < 5 else "yes"
    with sheet.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logs: list[str] = []
    result = import_calibration(sheet, log=logs.append)
    assert result == {"n": 20, "faithful": "17/20", "correct": "15/20"}
    assert any("17/20" in line and "15/20" in line for line in logs)
