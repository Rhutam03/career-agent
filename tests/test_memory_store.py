"""Visitor memory round trips through a throwaway sqlite file."""

import pytest

from career_agent import memory_store


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_store, "DB_PATH", tmp_path / "visitor_memory.db")


def test_remember_then_recall():
    memory_store.remember("role", "Hiring for an ML engineer position")
    notes = memory_store.recall("engineer")
    assert len(notes) == 1
    assert notes[0].topic == "role"
    assert "ML engineer" in notes[0].note


def test_recall_without_query_returns_most_recent_first():
    memory_store.remember("first", "older note")
    memory_store.remember("second", "newer note")
    notes = memory_store.recall()
    assert [n.topic for n in notes] == ["second", "first"]


def test_recall_matches_topic_as_well_as_body():
    memory_store.remember("timeline", "wants to hire before December")
    assert memory_store.recall("timeline")
    assert memory_store.recall("December")
    assert not memory_store.recall("kubernetes")


def test_topics_are_normalized_to_lowercase():
    entry = memory_store.remember("  Role ", "  padded  ")
    assert entry.topic == "role"
    assert entry.note == "padded"


def test_forget_all_empties_the_store():
    memory_store.remember("a", "one")
    memory_store.remember("b", "two")
    assert memory_store.forget_all() == 2
    assert memory_store.recall() == []
