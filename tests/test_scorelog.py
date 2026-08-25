"""The evaluation log has to survive a round trip, including junk lines."""

import pytest

from career_agent import scorelog


@pytest.fixture(autouse=True)
def temp_log(tmp_path, monkeypatch):
    monkeypatch.setattr(scorelog, "LOG_PATH", tmp_path / "evaluations.jsonl")


def test_record_then_load():
    scorelog.record({"question": "q1", "score": 8, "grounded": True})
    scorelog.record({"question": "q2", "score": 4, "grounded": False})
    rows = scorelog.load()
    assert [r["question"] for r in rows] == ["q1", "q2"]
    assert all("logged_at" in r for r in rows)


def test_load_skips_corrupt_lines():
    scorelog.record({"question": "good", "score": 9})
    with scorelog.LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write("this is not json\n")
    scorelog.record({"question": "also good", "score": 7})
    rows = scorelog.load()
    assert [r["question"] for r in rows] == ["good", "also good"]


def test_load_on_missing_file_is_empty():
    assert scorelog.load() == []


def test_committed_baseline_log_parses():
    from career_agent.paths import EVALUATION_LOG

    if not EVALUATION_LOG.exists():
        pytest.skip("no baseline log checked out")
    import json

    rows = [json.loads(l) for l in EVALUATION_LOG.read_text().splitlines() if l.strip()]
    assert rows
    for row in rows:
        assert {"run_id", "question", "attempt", "score", "grounded"} <= set(row)
