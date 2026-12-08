from eval.report import render

ITEMS = [
    {"id": "a", "type": "factual"},
    {"id": "b", "type": "factual"},
    {"id": "u", "type": "unanswerable"},
]


def test_report_renders_retrieval_and_answer_tables() -> None:
    retrieval = {"hybrid": {"n": 2, "recall_ctx": 0.5, "recall_20": 1.0, "mrr": 0.75}}
    answers = {
        "hybrid": [
            {"id": "a", "status": "answered"},
            {"id": "b", "status": "no_cited_answer"},
            {"id": "u", "status": "not_found"},
        ]
    }
    judged = {"hybrid": [{"id": "a", "faithful": True, "correct": False}]}
    calibration = {"n": 20, "faithful": "17/20", "correct": "15/20"}
    text = render(ITEMS, retrieval, answers, judged, calibration)
    assert "| hybrid | 2 | 0.500 | 1.000 | 0.750 |" in text
    assert "| hybrid | 3 | 1/2 | 1/2 | 1/1 | 1/1 | 0/1 |" in text
    assert "faithful 17/20, correct 15/20" in text


def test_report_without_answer_runs() -> None:
    text = render(ITEMS, {}, {}, {}, None)
    assert "No answer runs yet." in text
    assert "No calibration yet." in text
