"""Durable notes the agent keeps about a visitor between turns and sessions.

Retrieval covers what is in the profile documents. This covers what the visitor
themselves has said: the role they are hiring for, what they already asked, the
constraints they mentioned. The agent writes here through an MCP tool, so the
notes survive a page refresh in a way conversation history does not.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from career_agent.paths import MEMORY_DB as DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS visitor_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    topic TEXT NOT NULL,
    note TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS visitor_notes_topic ON visitor_notes (topic);
"""


@dataclass
class Note:
    created_at: str
    topic: str
    note: str

    def __str__(self) -> str:
        return f"({self.topic}) {self.note}"


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.executescript(SCHEMA)
    return connection


def remember(topic: str, note: str) -> Note:
    """Store one fact about the visitor under a short topic label."""
    entry = Note(datetime.now(timezone.utc).isoformat(timespec="seconds"), topic.strip().lower(), note.strip())
    with connect() as connection:
        connection.execute(
            "INSERT INTO visitor_notes (created_at, topic, note) VALUES (?, ?, ?)",
            (entry.created_at, entry.topic, entry.note),
        )
    return entry


def recall(query: str = "", limit: int = 8) -> list[Note]:
    """Return notes matching the query, most recent first.

    An empty query returns the most recent notes, which is what the agent wants
    at the start of a conversation before it knows what to look for.
    """
    with connect() as connection:
        if query.strip():
            pattern = f"%{query.strip()}%"
            rows = connection.execute(
                "SELECT created_at, topic, note FROM visitor_notes "
                "WHERE topic LIKE ? OR note LIKE ? ORDER BY id DESC LIMIT ?",
                (pattern, pattern, limit),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT created_at, topic, note FROM visitor_notes ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [Note(*row) for row in rows]


def forget_all() -> int:
    with connect() as connection:
        cursor = connection.execute("DELETE FROM visitor_notes")
        return cursor.rowcount


if __name__ == "__main__":
    remember("role", "Hiring for a machine learning engineer role, computer vision heavy")
    for note in recall():
        print(note)
